from optimum.onnxruntime import ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
import torch
from pathlib import Path

onnx_model_dir = Path("./onnx_llama_1b")
onnx_model_file = onnx_model_dir / "model.onnx"

quant_model_dir = Path("./onnx_llama_1b_quant")
quant_model_dir.mkdir(parents=True, exist_ok=True)

quant_config = AutoQuantizationConfig.avx512_vnni(is_static=False)

quantizer = ORTQuantizer.from_pretrained(onnx_model_dir, "model.onnx")
quantizer.quantize(
    save_dir=quant_model_dir,
    quantization_config=quant_config,
    file_suffix="",
    use_external_data_format=True
)

print(f"Quantize completed and saved at {quant_model_dir}")