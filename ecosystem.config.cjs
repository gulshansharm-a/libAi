module.exports = {
  apps: [
    {
      name: "libai-llama",
      cwd: "/workspace/libAi",
      script: "/opt/llama-cpp/llama-server",
      args: "-m /workspace/libAi/models/Qwen3.5-4B-Q4_K_M.gguf --alias Qwen3.5-4B-Q4_K_M --host 127.0.0.1 --port 18001 --parallel 10 -c 30720 -ngl 99 --no-webui --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 -b 512 -ub 256 --chat-template-kwargs '{\"enable_thinking\":false}' --no-cache-prompt --no-cache-idle-slots",
      interpreter: "none",
      autorestart: true,
      max_restarts: 1000,
      restart_delay: 3000,
      exp_backoff_restart_delay: 1000,
      env: {
        LD_LIBRARY_PATH: "/opt/llama-cpp:" + (process.env.LD_LIBRARY_PATH || "")
      },
      out_file: "/var/log/portal/libai-llama.log",
      error_file: "/var/log/portal/libai-llama.log",
      merge_logs: true,
      time: true
    },
    {
      name: "libai-tts",
      cwd: "/workspace/libAi",
      script: "/venv/main/bin/python",
      args: "-m uvicorn mithi_server:app --host 127.0.0.1 --port 18002 --workers 4",
      interpreter: "none",
      autorestart: true,
      max_restarts: 1000,
      restart_delay: 3000,
      exp_backoff_restart_delay: 1000,
      out_file: "/var/log/portal/libai-tts.log",
      error_file: "/var/log/portal/libai-tts.log",
      merge_logs: true,
      time: true
    },
    {
      name: "libai",
      cwd: "/workspace/libAi",
      script: "/venv/main/bin/python",
      args: "app.py",
      interpreter: "none",
      autorestart: true,
      max_restarts: 1000,
      restart_delay: 3000,
      exp_backoff_restart_delay: 1000,
      env: {
        OMP_NUM_THREADS: "4",
        STT_INTRA_THREADS: "4",
        LD_LIBRARY_PATH: "/venv/main/lib/python3.12/site-packages/nvidia/cufft/lib:" + (process.env.LD_LIBRARY_PATH || "")
      },
      out_file: "/var/log/portal/libai.log",
      error_file: "/var/log/portal/libai.log",
      merge_logs: true,
      time: true
    }
  ]
}
