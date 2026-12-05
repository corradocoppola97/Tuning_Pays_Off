# GPU image with the legacy TensorFlow stack used by the study.
FROM tensorflow/tensorflow:2.9.3-gpu
WORKDIR /workspace
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENTRYPOINT ["python", "-m", "tuning_pays_off"]
# docker build -t tuning-pays-off .
# docker run --gpus all -v $PWD/data:/workspace/data -v $PWD/results:/workspace/results tuning-pays-off run baseline-default
