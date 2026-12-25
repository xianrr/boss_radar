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

download_body_model() {
    file=$1
    model=${file%.*}
    url="https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/$model/FP16/$file"
    curl -fsSL --retry 2 -o "models/$file.part" "$url"
    echo "$2  models/$file.part" | shasum -a 256 -c
    mv "models/$file.part" "models/$file"
}
download_body_model person-detection-0202.xml 50fff87826a372356b33010a4b8a0676019118ca06d7f78317156bb044426aac
download_body_model person-detection-0202.bin 11599bdd44bf863d7d1783ed99b2bc406e7d6588ecd5b5ce8381e366cc634914
download_body_model person-reidentification-retail-0286.xml cc547e622d8aeabf97938213f68171bf59ac7d01c910ceadfea984aa96e5d1b5
download_body_model person-reidentification-retail-0286.bin d06beb9e2b2661d42b233f64ef623f3518fc46dc11f6b7dd53cda8962d9d1bd9
