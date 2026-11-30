#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

ls requirements-vllm.txt ml_training/llm_vllm.py
nvidia-smi || /usr/lib/wsl/lib/nvidia-smi

if ! command -v git >/dev/null || ! command -v curl >/dev/null; then
    sudo apt-get update
    sudo apt-get install -y git curl
fi

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

mkdir -p "$HOME/.venvs" tmp
kev_env="$HOME/.venvs/atomic-kev"
if [[ ! -x "$kev_env/bin/python" ]]; then
    uv venv --python 3.12 "$kev_env"
fi
uv pip install --python "$kev_env/bin/python" -r requirements-vllm.txt --torch-backend=cu129

health_url=http://127.0.0.1:8795/health
if curl -fs --max-time 3 "$health_url" >/dev/null; then
    echo "Порт 8795 уже занят. Остановите предыдущий сервер и запустите скрипт снова." >&2
    exit 1
fi

VLLM_USE_V2_MODEL_RUNNER=0 "$kev_env/bin/vllm-jev" serve jaredpalmer/kev-0.8b --workspace "$HOME/.cache/atomic-kev" \
    --host 127.0.0.1 --port 8795 --gpu-memory-utilization 0.70 --max-num-seqs "${KEV_MAX_NUM_SEQS:-4}" \
    > tmp/kev-server.log 2>&1 &
kev_pid=$!
trap 'kill "$kev_pid" 2>/dev/null || true' EXIT

echo "Ждём запуска KEV. Лог в tmp/kev-server.log."
until curl -fs --max-time 3 "$health_url" >/dev/null; do
    if ! kill -0 "$kev_pid" 2>/dev/null; then
        tail -n 50 tmp/kev-server.log >&2
        exit 1
    fi
    sleep 3
done

"$kev_env/bin/python" ml_training/llm_vllm.py "$@"
