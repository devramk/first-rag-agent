from transformers import AutoTokenizer, AutoModelForCausalLM
from optimum.exporters.onnx import export
from optimum.exporters.tasks import TasksManager
from pathlib import Path
import onnxruntime as ort

class ModelLoader:
    def __init__(
            self,
            model_id: str = "meta-llama/Llama-3.2-1B-Instruct",
            output_dir: Path = "./onnx_llama_1b",
            opset: int = 17,
            device: str = "cuda",
            task: str = "text-generation"
    ) -> None:
        self.model_id = model_id
        self.output_dir: Path = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.onnx_model_file = self.output_dir / "model.onnx"
        self.opset = opset
        self.task = task
        self.providers =  ort.get_available_providers()
        print("Available Providers: ", self.providers)
        self.device = device
        self.model = None
        self.tokenizer = None
        self.onnx_config = None

    def get_model(self) -> None: 
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id
        )

    def save_model(self) -> None:
        self.model.save_pretrained(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)

    def build_onnx_config(self) -> None:
        config_constructor = TasksManager.get_exporter_config_constructor(
            model = self.model,
            exporter="onnx",
            task=self.task
        )

        self.onnx_config = config_constructor(self.model.config)

    def onnx_export(self) -> None:
        export(
            model = self.model,
            config = self.onnx_config,
            output = self.onnx_model_file,
            opset = self.opset,
            device = self.device
        )

    def run(self) -> None:
        self.get_model()
        self.save_model()
        self.build_onnx_config()
        self.onnx_export()
        print("Export completed")

if __name__ == "__main__": 
    model_export = ModelLoader(
        model_id="meta-llama/Llama-3.2-1B-Instruct",
        output_dir="./onnx_llama_3b",
        opset=17,
        device="cuda",
        task="text-generation"
    )
    model_export.run()