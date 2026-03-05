from audio_evals.models.offline_model import OfflineModel
from audio_evals.base import PromptStruct
from typing import Dict, Any
from funasr import AutoModel
import json


class FunASRNanoModel(OfflineModel):
    def __init__(
        self, 
        path: str,              
        device: str = "cuda:0",  
        sample_params: Dict[str, Any] = None
    ):
        self.sample_params = sample_params or {}

        print(f"Loading FunASR model from: {path}")

        # 初始化 AutoModel
        model = AutoModel(
            model=path,
            trust_remote_code=True, # 允许加载
            remote_code="/home/arda/kai/LenovoSmartMeeting/Fun-ASR/model.py",
            device=device,
            # vad_model="fsmn-vad",
            # vad_kwargs={"max_single_segment_time": 30000},
        )
        # Disable dither for deterministic inference (dither is for training only)
        model.kwargs["frontend"].dither = 0.0
        if hasattr(model, "_base_kwargs_map") and "kwargs" in model._base_kwargs_map:
            model._base_kwargs_map["kwargs"]["frontend"].dither = 0.0
        self.model = model

    def inference(self, prompt: PromptStruct, **kwargs) -> str:
        audio_file = ""
        for content in prompt:
            if content["role"] == "user":
                for line in content["contents"]:
                    if line["type"] == "audio":
                        audio_file = line["value"]
                        break

        try:
            res = self.model.generate([audio_file], cache={}, batch_size=1)
            text = res[0]["text"] if res else ""
        except Exception as e:
            print(f"[Error] Inference failed: {e}")
            text = ""
        return json.dumps({"content": text}, ensure_ascii=False)