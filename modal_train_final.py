import modal
import sys
import os

image = (
    modal.Image.debian_slim(python_version="3.10")
    .run_commands(
        "apt-get update && apt-get install -y git build-essential",
        "pip install 'pip<24.1'"
    )
    .pip_install(
        "git+https://github.com/facebookresearch/fairseq.git@main",
        "tensorboardX",
        "torch",
        "numpy<2.0.0",
    )
    .add_local_dir("data/bin/final_hikp", remote_path="/data/bin/final_hikp")
    .add_local_dir("scripts", remote_path="/scripts")
)

app = modal.App("kinnauri-nmt-final")

volume = modal.Volume.from_name("kinnauri-checkpoints-final", create_if_missing=True)

@app.function(
    image=image,
    gpu="A10G",
    timeout=86400,
    volumes={"/checkpoints": volume},
)
def train():
    import subprocess
    import os
    
    print("Starting training on Modal...")
    print(f"Listing data dir: {os.listdir('/data/bin/final_hikp')}")
    
    os.makedirs("/checkpoints/logs", exist_ok=True)
    
    
    cmd = [
        "python3", "/scripts/train_final.py",
        "--data", "/data/bin/final_hikp",
        "--save-dir", "/checkpoints",
        "--log-dir", "/checkpoints/logs",
        "--max-update", "15000"
    ]
    
    print(f"Running command: {' '.join(cmd)}")
    
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        bufsize=1
    )
    
    for line in process.stdout:
        print(line, end='')
        
    process.wait()
    
    if process.returncode != 0:
        raise Exception(f"Training failed with exit code {process.returncode}")
        
    print("Training complete!")

@app.local_entrypoint()
def main():
    print("Launching training job on Modal...")
    train.remote()
