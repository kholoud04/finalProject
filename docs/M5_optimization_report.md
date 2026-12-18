Module 5: Model Optimization
1. Objective
Compare the pretrained YOLO26n PyTorch model with ONNX Runtime FP32, FP16, and INT8 post-training quantization (PTQ), measuring accuracy, speed, memory, and serialized model size.
2. Experimental Setup
- Hardware: AMD Ryzen 5 7535HS and NVIDIA GeForce RTX 2050 (4 GB VRAM), WSL2.
- Software: Python 3.12.16, Ultralytics 8.4.228, PyTorch 2.15.0+cu132, ONNX Runtime 1.32.0.
- Dataset: the same 375 COCO test images and 1,714 target instances, with labels mapped to the pretrained COCO class IDs.
- Fixed settings: 640 x 640 input, batch size 1, GPU device 0, confidence 0.001, IoU threshold 0.7, six target classes.
- No additional model training was performed.
3. Export and Quantization
The original yolo26n.pt was exported to static ONNX (opset 17) in FP32 and FP16. INT8 PTQ was exported using ONNX Runtime with 350 images (20% of the training split). A separate calibration.yaml directed the calibration loader to training images rather than validation or test images. The selected calibration subset's per-class coverage was not independently audited. FP16 was exported on CUDA, while the INT8 calibration/export was performed on CPU.
4. Detection Accuracy and Model Size
Model	         Size (MiB)	       Precision (%)      	Recall (%)	       mAP50 (%)	        mAP50-95 (%)
PyTorch FP32     5.29	           71.24	            56.33	           65.50	            47.60
ONNX FP32	     9.43	           71.24	            56.32	           65.38	            47.57
ONNX FP16        4.75	           72.21	            56.73	           65.85	            47.58
ONNX INT8 PTQ	 2.94	           72.59	            51.24	           62.68	            45.34
The exported models were evaluated on the same labeled test set. The FP32 and FP16 ONNX validations displayed NMS time-limit warnings, which should be considered when interpreting small differences in mAP. Serialized checkpoint sizes are reported as stored; the PyTorch checkpoint size does not necessarily represent its inference-time FP32 tensor size.
5. Performance Benchmark
Ten warm-up predictions were followed by timed predictions on all 375 test images. GPU synchronization was applied before and after each timed call. Timings include prediction preprocessing, model execution, and postprocessing, excluding disk image decoding. Each model was benchmarked in a separate process.
Model	        Meanlatency (ms)	     P95 (ms)	      Throughput (FPS)	        Peak RAM (MiB)	       Approx. GPU memory (MiB)
PyTorch FP32	29.38	                 46.74	          34.04	                    1802.51	               134
ONNX FP32	    25.86	                 38.97	          38.68	                    2094.97	               164
ONNX FP16	    23.03	                 35.55	          43.42	                    2324.30	               138
ONNX INT8 PTQ	45.53	                 63.78	          21.96	                    2113.08	               228
Peak RAM is process peak resident memory, including runtime overhead. GPU memory is an approximate sampled device-memory increase, not an exact per-process allocation or a guaranteed instantaneous peak. Results are from a single benchmark run per model.
6. Optimization Metrics
Compression ratio = baseline file size / optimized file size. Speedup = baseline mean latency / optimized mean latency. Accuracy drop = baseline mAP50-95 minus optimized mAP50-95, in percentage points (pp).
Model	            Compression ratio	             Speedup	            Accuracy drop (pp)
ONNX FP32	        0.56x	                         1.14x	                0.02
ONNX FP16	        1.11x	                         1.28x	                0.01
ONNX INT8 PTQ	    1.80x	                         0.65x	                2.26
7. Runtime Verification and Fallback
All ONNX exports returned finite outputs with shape (1, 84, 8400) on a fixed zero-input smoke test. FP32 and INT8 accept float32 input, while the GPU-exported FP16 model accepts float16 input. The INT8 model's float32 input does not imply that its internal weights and activations are unquantized.

The first direct ONNX Runtime session failed to load libcurand.so.10 and fell back to CPU. Calling onnxruntime.preload_dlls() resolved the CUDA library loading issue. Profiling one inference after preloading returned the following execution-provider node-event counts:
Export	                CUDA node events	               CPU node events
ONNX FP32	            274	                               0
ONNX FP16	            274	                               0
ONNX INT8 PTQ	        1099	                           96
INT8 also generated a warning about 96 memory-copy nodes. Mixed provider execution and data movement are plausible contributors to its greater measured latency. These counts do not measure the proportion of execution time spent on each device. Accuracy was checked with test-set mAP, not by requiring exact numerical equivalence of predictions.
8. Conclusion
ONNX FP16 is selected for subsequent deployment because it achieved the lowest mean and P95 latency and highest throughput, while keeping mAP50-95 near the baseline. INT8 PTQ produced the smallest file but reduced recall and mAP and increased latency on this hardware. FP16 uses more host RAM than the PyTorch baseline, so the selection prioritizes speed and accuracy over host RAM consumption.

INT8 QAT was not attempted because the advanced experiment was excluded from the project scope by the user; local QAT compatibility was not established. Results are limited to the tested hardware, dataset and settings.