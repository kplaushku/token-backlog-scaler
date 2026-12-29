FROM token-backlog-scaler:e2e
WORKDIR /app
COPY sim sim
COPY e2e e2e
ENTRYPOINT ["/app/.venv/bin/python", "-m", "e2e.fake_vllm"]
