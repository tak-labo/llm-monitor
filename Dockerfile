# Run with the GPU visible to nvidia-smi and the engines reachable on loopback:
#   docker build -t llm-monitor .
#   docker run -d --name llm-monitor --network host --gpus all -e NVIDIA_DRIVER_CAPABILITIES=utility \
#     -v llm-monitor:/data llm-monitor
FROM python:3.12-slim
WORKDIR /app
COPY llm_monitor ./llm_monitor
RUN useradd --system --uid 10001 monitor && mkdir /data && chown monitor /data
USER monitor
ENV LLM_MONITOR_DB=/data/llm-monitor.sqlite3 PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8765
CMD ["python", "-m", "llm_monitor"]
