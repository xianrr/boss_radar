#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p models
curl -fL -o models/face_detection_yunet_2023mar.onnx https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl -fL -o models/face_recognition_sface_2021dec.onnx https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
curl -fL -o models/head_detector_small_quantized.onnx https://huggingface.co/tinylens/head-detector-small/resolve/main/onnx/model_quantized.onnx
echo '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  models/face_detection_yunet_2023mar.onnx' | shasum -a 256 -c
echo '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79  models/face_recognition_sface_2021dec.onnx' | shasum -a 256 -c
echo 'e9e89a5620b6e1eef42eaf8379580b8c97ede0f965b77896194010fc1a2d12db  models/head_detector_small_quantized.onnx' | shasum -a 256 -c
