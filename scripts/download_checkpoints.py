import subprocess
import sys
from pathlib import Path

def main():
    volume_name = "kinnauri-checkpoints-final"
    remote_path = "/checkpoint_best.pt"
    local_dir = Path("checkpoints/final_hikp")
    local_path = local_dir / "checkpoint_best.pt"
    
    print(f"Downloading checkpoint from Modal volume '{volume_name}'...")
    print(f"Remote: {remote_path}")
    print(f"Local:  {local_path}")
    
    local_dir.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        "uv", "run", "modal", "volume", "get",
        volume_name,
        remote_path,
        str(local_dir)
    ]
    
    print(f"Running: {' '.join(cmd)}")
    
    subprocess.run(cmd, check=True)
    print("\nDownload complete!")
    print(f"Model saved to: {local_path}")
    
if __name__ == "__main__":
    main()
