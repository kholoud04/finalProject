import torch
import onnxruntime as ort
ort.preload_dlls()
import numpy as np
import json
from collections import Counter

models = ["yolo26n_fp32.onnx", "yolo26n_fp16.onnx", "yolo26n_int8.onnx"]

for model in models:

    options = ort.SessionOptions()
    options.enable_profiling = True  #مراقبة وتسجيل تفاصيل تنفيذ العمليات داخل الموديل أثناء تشغيله

    session = ort.InferenceSession(
        model,
        sess_options=options,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )

    input_info = session.get_inputs()[0]

    dtype = (
        np.float16
        if input_info.type == "tensor(float16)"
        else np.float32
    )

    sample = np.zeros((1, 3, 640, 640), dtype=dtype)

    result = session.run(None, {input_info.name: sample})

    profile = session.end_profiling()

    with open(profile) as f:
        events = json.load(f)

    providers = Counter(
        event["args"]["provider"]
        for event in events
        if event.get("cat") == "Node"
        and "provider" in event.get("args", {})
    )

    print("Model:", model)
    print("Input Type:", input_info.type)
    print("Output Shape:", result[0].shape)
    print("Valid Output:", np.isfinite(result[0]).all())
    print("Providers:", providers)
    print("========================")

    del session

    