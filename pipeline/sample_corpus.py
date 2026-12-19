#!/usr/bin/env python3
"""Generate a realistic synthetic bash workflow & natural-language intent corpus."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class IntentCommand:
    """Natural-language descriptions paired with a canonical bash command."""

    intents: tuple[str, ...]
    command: str


# Realistic sequential shell sessions representing common developer/ops workflows.
WORKFLOW_SESSIONS: list[list[str]] = [
    [
        "git status",
        "git diff --stat",
        "git add -p",
        'git commit -m "fix race condition in worker pool"',
        "git push origin HEAD",
    ],
    [
        "git fetch origin",
        "git checkout -b feat/vector-index origin/main",
        "cargo test --workspace",
        "git add cli/src/index.rs",
        'git commit -m "add binary vector index"',
        "git push -u origin feat/vector-index",
    ],
    [
        "git log --oneline -n 20",
        "git rebase -i HEAD~3",
        "git push --force-with-lease",
    ],
    [
        "git stash push -m wip",
        "git checkout main",
        "git pull --rebase",
        "git checkout feat/onnx-int8",
        "git stash pop",
    ],
    [
        "docker build -t api-server:latest .",
        "docker images --digests",
        "docker run --rm -p 8080:8080 api-server:latest",
        "docker ps -a",
        "docker logs -f --tail 100 api-server",
    ],
    [
        "docker compose build",
        "docker compose up -d",
        "docker compose ps",
        "docker compose logs -f web",
        "docker compose down --remove-orphans",
    ],
    [
        "docker system df",
        "docker container prune -f",
        "docker image prune -af --filter until=168h",
    ],
    [
        "kubectl get pods -A",
        "kubectl describe pod api-7f9b6d8c4-x9k2m -n production",
        "kubectl logs -f deployment/api -n production --tail=200",
        "kubectl rollout status deployment/api -n production",
    ],
    [
        "kubectl get nodes -o wide",
        "kubectl top pods -n production --sort-by=memory",
        "kubectl exec -it deployment/api -n production -- /bin/sh",
    ],
    [
        "python3 -m venv .venv",
        "source .venv/bin/activate",
        "pip install -r requirements.txt",
        "pytest -v --tb=short",
    ],
    [
        "ruff check .",
        "ruff format --check .",
        "mypy src/",
        "pytest -q -k test_sanitize",
    ],
    [
        "cargo check --all-targets",
        "cargo clippy -- -D warnings",
        "cargo test --release",
        "cargo build --release --target x86_64-unknown-linux-musl",
    ],
    [
        "du -ah . | sort -rh | head -n 20",
        "df -hT",
        "lsblk -f",
        "ncdu /var/log",
    ],
    [
        "ps aux --sort=-%mem | head -n 15",
        "ss -tulpn",
        "lsof -i :8080",
        "kill -TERM 12345",
    ],
    [
        "sudo systemctl status nginx",
        "sudo nginx -t",
        "sudo systemctl reload nginx",
        "journalctl -u nginx -n 100 --no-pager",
    ],
    [
        "journalctl -p err -b --no-pager",
        "dmesg -T | tail -n 50",
        "free -h",
        "vmstat 1 5",
    ],
    [
        "tar -czf backup-logs.tar.gz /var/log/app",
        "tar -tzf backup-logs.tar.gz | head -n 20",
        "rsync -avz --progress ./dist/ <USER>@<INTERNAL_HOST>:/var/www/app/",
    ],
    [
        "rg -n \"TODO|FIXME\" src/",
        "fd -e rs -e py src/",
        "wc -l cli/src/*.rs",
    ],
    [
        "curl -sSf http://localhost:8080/healthz | jq .",
        "curl -s -o /dev/null -w \"%{http_code} %{time_total}s\\n\" https://example.com",
        "dig +short example.com A",
    ],
    [
        "nvidia-smi",
        "htop",
        "watch -n 2 'ps aux | grep python'",
    ],
    [
        "sqlite3 data/metrics.db '.tables'",
        "sqlite3 data/metrics.db 'SELECT count(*) FROM events;'",
    ],
    [
        "tmux new -s dev",
        "tmux ls",
        "tmux attach -t dev",
    ],
]

# Curated natural language intent -> bash command pairs
INTENT_COMMANDS: list[IntentCommand] = [
    IntentCommand(("find large files", "largest files in current directory", "disk usage sorted"), "du -ah . | sort -rh | head -n 20"),
    IntentCommand(("check free disk space", "show filesystem disk usage"), "df -hT"),
    IntentCommand(("show listening ports", "check which process uses a port", "open tcp sockets"), "ss -tulpn"),
    IntentCommand(("find process using port 8080", "who is listening on 8080"), "lsof -i :8080"),
    IntentCommand(("top memory consuming processes", "sort processes by ram usage"), "ps aux --sort=-%mem | head -n 15"),
    IntentCommand(("top cpu processes", "sort processes by cpu"), "ps aux --sort=-%cpu | head -n 15"),
    IntentCommand(("check memory and swap usage", "how much ram is free"), "free -h"),
    IntentCommand(("recent git commits", "compact git commit history"), "git log --oneline -n 20"),
    IntentCommand(("git branches sorted by recent", "list branches by last commit date"), "git branch --sort=-committerdate"),
    IntentCommand(("undo last git commit keep changes", "soft reset last commit"), "git reset --soft HEAD~1"),
    IntentCommand(("discard unstaged git changes", "restore working tree files"), "git restore ."),
    IntentCommand(("search text recursively in files", "grep with line numbers"), 'rg -n "pattern" src/'),
    IntentCommand(("find files modified in last day", "recently changed files"), "find . -type f -mtime -1"),
    IntentCommand(("find files larger than 100MB", "locate huge files"), "find / -type f -size +100M 2>/dev/null"),
    IntentCommand(("compress directory with tar gzip", "create tar gz archive"), "tar -czf archive.tar.gz ./dir"),
    IntentCommand(("extract tar gz archive", "unpack tarball"), "tar -xzf archive.tar.gz"),
    IntentCommand(("sync directory over ssh with progress", "copy files incrementally with rsync"), "rsync -avz --progress ./src/ <USER>@<INTERNAL_HOST>:/dst/"),
    IntentCommand(("follow systemd service logs", "tail journalctl for service"), "journalctl -u nginx -f --no-pager"),
    IntentCommand(("show kernel errors since boot", "systemd error logs"), "journalctl -p err -b --no-pager"),
    IntentCommand(("check docker disk usage", "docker storage size"), "docker system df"),
    IntentCommand(("clean unused docker containers and images", "prune docker"), "docker system prune -af"),
    IntentCommand(("shell into running docker container", "exec bash inside container"), "docker exec -it app /bin/sh"),
    IntentCommand(("list running docker containers", "show active containers"), "docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'"),
    IntentCommand(("kubernetes pod logs", "stream logs from k8s deployment"), "kubectl logs -f deployment/api -n production --tail=200"),
    IntentCommand(("kubernetes pods across all namespaces", "list all k8s pods"), "kubectl get pods -A"),
    IntentCommand(("run pytest verbosely", "run python unit tests"), "pytest -v --tb=short"),
    IntentCommand(("create python virtual environment", "init venv"), "python3 -m venv .venv"),
    IntentCommand(("build static rust musl binary", "compile static release binary in rust"), "cargo build --release --target x86_64-unknown-linux-musl"),
    IntentCommand(("run rust clippy linter", "strict rust lint check"), "cargo clippy --all-targets -- -D warnings"),
    IntentCommand(("measure http endpoint response time", "curl timing check"), 'curl -s -o /dev/null -w "%{http_code} %{time_total}s\\n" https://example.com'),
    IntentCommand(("pretty print json from curl", "fetch json api with jq"), "curl -sSf http://localhost:8080/healthz | jq ."),
    IntentCommand(("generate ssh ed25519 key", "create new ssh keypair"), 'ssh-keygen -t ed25519 -C "user@example.com"'),
    IntentCommand(("watch command output every 2 seconds", "poll command repeatedly"), "watch -n 2 'ps aux | grep python'"),
    IntentCommand(("count lines of code in files", "line count rust sources"), "wc -l cli/src/*.rs"),
    IntentCommand(("check dns records for domain", "dns lookup A record"), "dig +short example.com A"),
    IntentCommand(("verify ssl certificate expiry", "inspect tls cert with openssl"), "openssl s_client -connect example.com:443 -servername example.com </dev/null 2>/dev/null | openssl x509 -noout -dates"),
    IntentCommand(("run huggingface optimum onnx export", "export transformer model to onnx"), "optimum-cli export onnx --model ./model ./onnx_out/"),
    IntentCommand(("check open file descriptors", "count open files"), "lsof | wc -l"),
    IntentCommand(("show cpu architecture and cores", "inspect cpu info"), "lscpu"),
    IntentCommand(("check listening firewall rules", "ufw firewall status"), "sudo ufw status verbose"),
]

# Parameterized command templates for broad coverage
PARAM_TEMPLATES: list[tuple[list[str], str]] = [
    (["api", "worker", "auth", "billing", "indexer", "gateway"], "docker build -t {0}:latest ."),
    (["api", "worker", "auth", "billing", "indexer", "gateway"], "docker logs -f --tail 100 {0}"),
    (["api", "worker", "auth", "billing", "indexer", "gateway"], "kubectl rollout restart deployment/{0} -n production"),
    (["api", "worker", "auth", "billing", "indexer", "gateway"], "kubectl describe deployment/{0} -n production"),
    (["nginx", "postgresql", "redis", "docker", "ssh", "caddy"], "sudo systemctl restart {0}"),
    (["nginx", "postgresql", "redis", "docker", "ssh", "caddy"], "sudo systemctl status {0}"),
    (["nginx", "postgresql", "redis", "docker", "ssh", "caddy"], "journalctl -u {0} -n 50 --no-pager"),
    (["main", "develop", "release", "feat/onnx", "fix/auth", "chore/deps"], "git checkout {0}"),
    (["main", "develop", "release", "feat/onnx", "fix/auth", "chore/deps"], "git merge --no-ff {0}"),
    (["main", "develop", "release", "feat/onnx", "fix/auth", "chore/deps"], "git diff {0}..HEAD --stat"),
    (["80", "443", "3000", "5432", "6379", "8080", "9090"], "lsof -i :{0}"),
    (["80", "443", "3000", "5432", "6379", "8080", "9090"], "ss -ltnp 'sport = :{0}'"),
    (["rs", "py", "ts", "go", "toml", "yaml"], "fd -e {0} ."),
    (["rs", "py", "ts", "go", "toml", "yaml"], "rg -t {0} 'TODO' ."),
    (["10", "20", "50", "100", "500"], "tail -n {0} /var/log/syslog"),
    (["10", "20", "50", "100", "500"], "head -n {0} data/train.jsonl"),
]


def generate_corpus(seed: int = 42, repeat_sessions: int = 6) -> tuple[list[list[str]], list[IntentCommand]]:
    """Return synthetic sequential sessions and natural-language intent pairs."""
    rng = random.Random(seed)
    sessions: list[list[str]] = []

    # Shuffle session order across repeats while preserving intra-session command transitions
    for _ in range(repeat_sessions):
        shuffled = list(WORKFLOW_SESSIONS)
        rng.shuffle(shuffled)
        sessions.extend(shuffled)

    # Add parameterized mini-sessions so workflows around varied services/ports/branches exist
    for values, tmpl in PARAM_TEMPLATES:
        for val in values:
            cmd = tmpl.format(val)
            sessions.append([cmd])

    return sessions, list(INTENT_COMMANDS)
