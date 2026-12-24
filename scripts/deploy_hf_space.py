import os
from pathlib import Path
from huggingface_hub import HfApi, create_repo

def deploy():
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("❌ Please export your Hugging Face WRITE token first:")
        print("   export HF_TOKEN='hf_...'")
        return

    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/sd-lora-ablation-workbench"

    print(f"[1/3] Creating/verifying Hugging Face Space: {repo_id} ...")
    create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio",
        exist_ok=True,
        token=token,
    )

    # Create Space-compatible requirements.txt
    space_reqs = "\n".join([
        "torch",
        "diffusers>=0.27.0",
        "transformers>=4.38.0",
        "accelerate",
        "safetensors",
        "pandas",
        "numpy",
        "matplotlib",
        "Pillow",
        "fastapi",
        "uvicorn",
        "-e .",
    ])
    Path("requirements.txt").write_text(space_reqs + "\n")

    print("[2/3] Uploading codebase, LoRA adapters (15 MB total), and SVD plots to Space...")
    api.upload_folder(
        folder_path=".",
        repo_id=repo_id,
        repo_type="space",
        ignore_patterns=[
            ".venv/*", ".venv/**", "__pycache__/*", "*.pyc", ".git/*",
            "*.bak", ".pytest_cache/*", "outputs/samples/*"
        ],
    )
    print(f"\n✅ [3/3] LIVE SPACE DEPLOYED SUCCESSFULLY!")
    print(f"🔗 Public URL: https://huggingface.co/spaces/{repo_id}")

if __name__ == "__main__":
    deploy()
