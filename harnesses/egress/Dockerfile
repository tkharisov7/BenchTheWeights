# Egress proxy: CONNECT to an allowlist, every request logged. Also the base of the Codex OpenRouter relay.
FROM python:3.12-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30
LABEL org.benchtheweights.home-scratch="1"
ENV TMPDIR=/root/.btw-tmp TMP=/root/.btw-tmp TEMP=/root/.btw-tmp TMUX_TMPDIR=/root/.btw-tmp
RUN install -d -m 0700 /root/.btw-tmp
COPY egress_proxy.py /opt/egress_proxy.py
RUN mkdir -p /var/log/egress
ENV EGRESS_ALLOW=api.anthropic.com:443 EGRESS_PORT=3128 PYTHONUNBUFFERED=1
EXPOSE 3128
CMD ["python", "/opt/egress_proxy.py"]
