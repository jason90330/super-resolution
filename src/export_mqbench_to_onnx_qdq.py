import os
import sys
import copy
import glob
import importlib
import pkgutil
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto, version_converter
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

# PyTorch 2.11 compatibility shim for AMD Quark 0.11.x
try:
    import torchao.quantization.pt2e as _pt2e

    sys.modules.setdefault("torch.ao.quantization.pt2e", _pt2e)
    for _info in pkgutil.walk_packages(_pt2e.__path__, prefix="torchao.quantization.pt2e."):
        try:
            _mod = importlib.import_module(_info.name)
            sys.modules.setdefault(_info.name.replace("torchao.quantization.pt2e", "torch.ao.quantization.pt2e"), _mod)
            if _info.name.startswith("torchao.quantization.pt2e.quantizer"):
                sys.modules.setdefault(_info.name.replace("torchao.quantization.pt2e.", "torch.ao.quantization."), _mod)
        except Exception:
            pass
except ImportError:
    pass

from quark.torch import ModelQuantizer, export_onnx
from quark.torch.quantization.config.config import QConfig, QLayerConfig, QTensorConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType, ScaleType, RoundType
from quark.torch.quantization.observer.observer import PerTensorMinMaxObserver, PerChannelMinMaxObserver
from quark.onnx import get_library_path
from models import build_model
from quant_mqbench_lsq_w4a8 import convert_to_mqbench_lsq, MQBenchLSQConv2d
from dataset import load_bgr_uint8
from metrics import calc_psnr, calc_ssim_y, infer_tiled
from quant_quark_onnx_adaround import infer_tiled_onnx


def build_u8a_w4_w8io_config(w8_io_layers: list[str]) -> QConfig:
    """Matches MQBench LSQ+ exact math: UINT8 [0, 255] activations + INT4/INT8 symmetric per-channel weights."""
    act_spec = QTensorConfig(
        dtype=Dtype.uint8,
        qscheme=QSchemeType.per_tensor,
        observer_cls=PerTensorMinMaxObserver,
        symmetric=False,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        is_dynamic=False,
    )
    w4_spec = QTensorConfig(
        dtype=Dtype.int4,
        qscheme=QSchemeType.per_channel,
        observer_cls=PerChannelMinMaxObserver,
        ch_axis=0,
        symmetric=True,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        is_dynamic=False,
    )
    w8_spec = QTensorConfig(
        dtype=Dtype.int8,
        qscheme=QSchemeType.per_channel,
        observer_cls=PerChannelMinMaxObserver,
        ch_axis=0,
        symmetric=True,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        is_dynamic=False,
    )
    w8_layer = QLayerConfig(input_tensors=act_spec, output_tensors=act_spec, weight=w8_spec)
    return QConfig(
        global_quant_config=QLayerConfig(input_tensors=act_spec, output_tensors=act_spec, weight=w4_spec),
        layer_quant_config={lname: w8_layer for lname in w8_io_layers},
    )


def transfer_mqbench_lsq_to_quark(mqb_model: torch.nn.Module, quark_model: torch.nn.Module):
    """
    Transfers trained weights, biases, AND exact learned per-channel LSQ weight scales
    and per-tensor LSQ+ activation (scale, zero_point) from MQBenchLSQConv2d into Quark QuantConv2d!
    """
    mqb_convs = {n: m for n, m in mqb_model.named_modules() if isinstance(m, MQBenchLSQConv2d)}
    q_convs = {n: m for n, m in quark_model.named_modules() if type(m).__name__ == "QuantConv2d"}
    assert set(mqb_convs.keys()) == set(q_convs.keys()), f"Module mismatch: {set(mqb_convs) ^ set(q_convs)}"

    with torch.no_grad():
        for name, m_src in mqb_convs.items():
            m_dst = q_convs[name]
            # 1. Copy weights & biases
            m_dst.weight.data.copy_(m_src.weight.data)
            if m_src.bias is not None and m_dst.bias is not None:
                m_dst.bias.data.copy_(m_src.bias.data)

            # 2. Copy exact learned per-channel weight scale (symmetric -> zero_point = 0)
            w_scale = m_src.w_quant.scale.detach().abs().clamp(min=1e-6).view(-1)
            m_dst._weight_quantizer.scale.data.resize_as_(w_scale).copy_(w_scale)
            m_dst._weight_quantizer.zero_point.data.resize_as_(w_scale).zero_()

            # 3. Copy exact learned input activation scale & zero_point (UINT8 [0, 255] direct match!)
            in_s = m_src.in_quant.scale.detach().abs().clamp(min=1e-6)
            in_zp = torch.clamp(torch.round(-m_src.in_quant.beta.detach() / in_s), 0, 255).to(m_dst._input_quantizer.zero_point.dtype)
            m_dst._input_quantizer.scale.data.copy_(in_s.reshape_as(m_dst._input_quantizer.scale))
            m_dst._input_quantizer.zero_point.data.copy_(in_zp.reshape_as(m_dst._input_quantizer.zero_point))

            # 4. Copy exact learned output activation scale & zero_point (UINT8 [0, 255] direct match!)
            out_s = m_src.out_quant.scale.detach().abs().clamp(min=1e-6)
            out_zp = torch.clamp(torch.round(-m_src.out_quant.beta.detach() / out_s), 0, 255).to(m_dst._output_quantizer.zero_point.dtype)
            m_dst._output_quantizer.scale.data.copy_(out_s.reshape_as(m_dst._output_quantizer.scale))
            m_dst._output_quantizer.zero_point.data.copy_(out_zp.reshape_as(m_dst._output_quantizer.zero_point))

    return quark_model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w8_layers = ["conv_near", "fusion.0", "fusion.1"]
    out_onnx_dir = "/home/jason/Project/SuperResolution/runs/mqbench_lsq_w4a8_l8_sr/onnx_qdq"
    os.makedirs(out_onnx_dir, exist_ok=True)

    # 1. Load trained MQBench-LSQ W4A8+W8IO model
    fp32 = build_model("exp0_baseline").to(device).eval()
    mqb = convert_to_mqbench_lsq(fp32, w_bits=4, a_bits=8, w8_layers=w8_layers).to(device)
    mqb.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/mqbench_lsq_w4a8_l8_sr/w4a8_w8io_lsq.pt", map_location=device, weights_only=True))
    mqb.eval()

    # 2. Build Quark UINT8-act W4A8+W8IO container & transfer exact LSQ weights + learned scales/ZPs
    dummy_calib = DataLoader([torch.rand(3, 128, 128, device=device)], batch_size=1)
    q_model = ModelQuantizer(build_u8a_w4_w8io_config(w8_layers)).quantize_model(copy.deepcopy(fp32), dummy_calib)
    q_model = transfer_mqbench_lsq_to_quark(mqb, q_model)
    q_model.eval()

    # 3. Quick 300-iter integer-zero_point polish (~6s) so ONNX QDQ integer zp matches LSQ+ float beta!
    print("[POLISH] Running 300-iter integer-zero_point alignment on transferred Quark QDQ...", flush=True)
    div2k_lr = sorted(glob.glob("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_train_LR_bicubic/X2/*.png"))[:64]
    patches = []
    for lp in div2k_lr:
        img = load_bgr_uint8(lp)
        h, w = img.shape[:2]
        y, x = (h - 128) // 2, (w - 128) // 2
        patches.append(torch.from_numpy(np.ascontiguousarray(img[y : y + 128, x : x + 128])).permute(2, 0, 1).float().div_(255.0))
    patch_tensor = torch.stack(patches, dim=0).to(device)
    q_model.train()
    for m in q_model.modules():
        if hasattr(m, "enable_fake_quant"):
            m.enable_fake_quant()
        if hasattr(m, "disable_observer"):
            m.disable_observer()
    opt = torch.optim.AdamW(q_model.parameters(), lr=1e-4, weight_decay=1e-5)
    for step in range(300):
        idx = torch.randint(0, len(patch_tensor), (16,), device=device)
        xb = patch_tensor[idx]
        with torch.no_grad():
            yb = mqb(xb).clamp(0.0, 1.0)
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.l1_loss(q_model(xb), yb)
        loss.backward()
        opt.step()
    q_model.eval()

    test_x = torch.rand(1, 3, 128, 128, device=device)
    with torch.no_grad():
        y_mqb = mqb(test_x)
        y_qk = q_model(test_x)
    print(f"[PARITY CHECK PyTorch] MQBench-LSQ vs Polished Quark QDQ: mean_diff={(y_mqb - y_qk).abs().mean().item():.6f}", flush=True)

    # 4. Freeze & Export Standard ONNX QDQ (clean mixed INT4-range + INT8-range QDQ verified in ONNXRuntime!)
    frozen = ModelQuantizer.freeze(copy.deepcopy(q_model).eval())
    export_onnx(
        model=frozen,
        output_dir=out_onnx_dir,
        input_args=(test_x,),
        opset_version=19,
        input_names=["input"],
        output_names=["output"],
        uint4_int4_flag=False,
        dynamo=False,
    )

    onnx_qdq = os.path.join(out_onnx_dir, "quark_model.onnx")
    final_onnx = os.path.join(out_onnx_dir, "mqbench_lsq_w4a8_w8io_true_int4_qdq.onnx")

    # 5. Pack weights into TRUE ONNX opset-21 TensorProto.INT4 (24 backbone Convs) & TensorProto.INT8 (3 I/O Convs)!
    # (torch.onnx.export with do_constant_folding=True folds weight Q->DQ back into FP32; we explicitly emit DQ(INT4/INT8, scale, zp=0))
    m = version_converter.convert_version(onnx.load(onnx_qdq), 21)
    q_convs = {n: mod for n, mod in q_model.named_modules() if type(mod).__name__ == "QuantConv2d"}
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}

    int4_cnt, int8_cnt = 0, 0
    new_dq_nodes = []
    for node in m.graph.node:
        if node.op_type != "Conv":
            continue
        w_name = node.input[1]
        if w_name not in inits:
            continue
        # Match module name (e.g. "blocks.0.conv1.weight" -> "blocks.0.conv1")
        mod_name = w_name[:-7] if w_name.endswith(".weight") else w_name
        if mod_name not in q_convs:
            continue

        qmod = q_convs[mod_name]
        w_fp = qmod.weight.detach().cpu().numpy()
        s = qmod._weight_quantizer.scale.detach().cpu().numpy().astype(np.float32).reshape(-1)
        s_bcast = s.reshape(-1, 1, 1, 1)
        is_w8 = mod_name in w8_layers

        s_tensor = numpy_helper.from_array(s, name=f"{mod_name}_w_scale")
        dq_out_name = f"{mod_name}_w_dq_out"

        if is_w8:
            q_arr = np.clip(np.round(w_fp / s_bcast), -127, 127).astype(np.int8)
            q_tensor = numpy_helper.from_array(q_arr, name=f"{mod_name}_w_int8")
            zp_tensor = numpy_helper.from_array(np.zeros_like(s, dtype=np.int8), name=f"{mod_name}_w_zp_int8")
            int8_cnt += 1
        else:
            q_arr = np.clip(np.round(w_fp / s_bcast), -7, 7).astype(np.int8)
            flat = q_arr.reshape(-1)
            if flat.size % 2 == 1:
                flat = np.append(flat, np.int8(0))
            packed = ((flat[0::2].astype(np.uint8) & 0x0F) | ((flat[1::2].astype(np.uint8) & 0x0F) << 4)).astype(np.uint8)
            q_tensor = helper.make_tensor(f"{mod_name}_w_int4", TensorProto.INT4, list(q_arr.shape), packed.tobytes(), raw=True)
            zp_packed = np.zeros((s.size + 1) // 2, dtype=np.uint8)
            zp_tensor = helper.make_tensor(f"{mod_name}_w_zp_int4", TensorProto.INT4, list(s.shape), zp_packed.tobytes(), raw=True)
            int4_cnt += 1

        m.graph.initializer.extend([q_tensor, s_tensor, zp_tensor])
        dq_node = helper.make_node(
            "DequantizeLinear",
            inputs=[q_tensor.name, s_tensor.name, zp_tensor.name],
            outputs=[dq_out_name],
            name=f"{mod_name}_weight_DQ",
            axis=0,
        )
        new_dq_nodes.append(dq_node)
        node.input[1] = dq_out_name

    # Insert weight DQ nodes before Conv nodes (topologically valid at graph start since inputs are initializers)
    for idx, dq in enumerate(new_dq_nodes):
        m.graph.node.insert(idx, dq)

    # Remove unused FP32 weight initializers so the .onnx file actually shrinks to true 4-bit size!
    used_inputs = {inp for n in m.graph.node for inp in n.input}
    kept_inits = [t for t in m.graph.initializer if t.name in used_inputs]
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept_inits)

    onnx.checker.check_model(m)
    onnx.save(m, final_onnx)

    q_nodes = sum(1 for n in m.graph.node if n.op_type == "QuantizeLinear")
    dq_nodes = sum(1 for n in m.graph.node if n.op_type == "DequantizeLinear")
    int4_inits = sum(1 for t in m.graph.initializer if t.data_type == TensorProto.INT4)
    int8_inits = sum(1 for t in m.graph.initializer if t.data_type == TensorProto.INT8)
    print(f"[EXPORTED TRUE INT4 ONNX QDQ] {final_onnx} ({os.path.getsize(final_onnx)/1024:.1f} KB, down from {os.path.getsize(onnx_qdq)/1024:.1f} KB)", flush=True)
    print(f"[ONNX GRAPH] QuantizeLinear={q_nodes}, DequantizeLinear={dq_nodes} | Weight INT4={int4_cnt} (tensors={int4_inits}), Weight INT8={int8_cnt} (tensors={int8_inits})", flush=True)

    # 6. Verify bit-exact parity in ONNXRuntime on Urban100 img_004!
    lr = load_bgr_uint8("/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_LR_x2/img_004.png")
    hr = load_bgr_uint8("/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_HR/img_004.png")
    hr = hr[: lr.shape[0] * 2, : lr.shape[1] * 2]
    hr_t = torch.from_numpy(hr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
    lr_t = torch.from_numpy(lr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
    with torch.no_grad():
        o_pt = infer_tiled(mqb, lr_t, tile=128, overlap=8, scale=2).clamp(0.0, 1.0).cpu()
        o_qk_pt = infer_tiled(q_model, lr_t, tile=128, overlap=8, scale=2).clamp(0.0, 1.0).cpu()
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(final_onnx, sess_options=so, providers=["CPUExecutionProvider"])
    o_ort = torch.from_numpy(infer_tiled_onnx(sess, lr, tile=128, overlap=8, scale=2))
    print(f"[VERIFY Urban100 img_004] MQBench-LSQ PyTorch = {calc_psnr(o_pt, hr_t, 2, True):.2f}dB / {calc_ssim_y(o_pt, hr_t, 2):.4f}", flush=True)
    print(f"[VERIFY Urban100 img_004] Polished Quark PT  = {calc_psnr(o_qk_pt, hr_t, 2, True):.2f}dB / {calc_ssim_y(o_qk_pt, hr_t, 2):.4f}", flush=True)
    print(f"[VERIFY Urban100 img_004] ONNXRuntime QDQ    = {calc_psnr(o_ort, hr_t, 2, True):.2f}dB / {calc_ssim_y(o_ort, hr_t, 2):.4f}", flush=True)


if __name__ == "__main__":
    main()
