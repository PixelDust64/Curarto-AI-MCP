#!/usr/bin/env bash
# Fonte comum: source scripts/env.sh
# Ativa o ambiente do curator: conda (env "curator") ou .venv criado com uv.
CURATOR_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$CURATOR_ROOT/.env" ]; then
  set -a
  # shellcheck source=/dev/null
  source "$CURATOR_ROOT/.env"
  set +a
fi
if [ -z "${CURATOR_DB_PATH:-}" ] && command -v stat >/dev/null 2>&1; then
  _fs_type="$(stat -f -c %T "${CURATOR_WORKSPACE:-$CURATOR_ROOT}" 2>/dev/null || true)"
  case "$_fs_type" in
    cifs|smb2|smbfs)
      export CURATOR_DB_PATH="${XDG_DATA_HOME:-$HOME/.local/share}/curator_clean/db"
      mkdir -p "$CURATOR_DB_PATH"
      ;;
  esac
fi
CURATOR_ENV_NAME="${CURATOR_ENV_NAME:-curator}"
CURATOR_ENV_BACKEND="${CURATOR_ENV_BACKEND:-auto}"   # auto | conda | uv

# Garante uv (~/.local/bin) e Node via NVM no PATH mesmo em shells não-interativos
[ -d "$HOME/.local/bin" ] && case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) PATH="$HOME/.local/bin:$PATH";; esac
if ! command -v npm >/dev/null 2>&1 && [ -d "$HOME/.nvm/versions/node" ]; then
  _latest_node="$(ls -1d "$HOME/.nvm/versions/node"/v* 2>/dev/null | sort -V | tail -n 1 || true)"
  [ -n "$_latest_node" ] && [ -d "$_latest_node/bin" ] && PATH="$_latest_node/bin:$PATH"
fi
export PATH

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
if [ -n "${CURATOR_CUDA_VISIBLE_DEVICES:-}" ]; then
  export CUDA_VISIBLE_DEVICES="$CURATOR_CUDA_VISIBLE_DEVICES"
fi

_curator_find_conda() {
  local base="${CURATOR_CONDA_BASE:-}"
  if [ -z "$base" ] && command -v conda >/dev/null 2>&1; then
    base="$(conda info --base 2>/dev/null || true)"
  fi
  if [ -z "$base" ]; then
    for c in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/mambaforge" "$HOME/anaconda3" "/opt/conda"; do
      if [ -f "$c/etc/profile.d/conda.sh" ]; then base="$c"; break; fi
    done
  fi
  [ -n "$base" ] && [ -f "$base/etc/profile.d/conda.sh" ] && echo "$base"
}

curator_resolve_backend() {
  if [ "$CURATOR_ENV_BACKEND" != "auto" ]; then echo "$CURATOR_ENV_BACKEND"; return; fi
  if [ -x "$CURATOR_ROOT/.venv/bin/python" ]; then echo "uv"; return; fi
  if [ -n "$(_curator_find_conda)" ]; then echo "conda"; return; fi
  if command -v uv >/dev/null 2>&1; then echo "uv"; return; fi
  echo "none"
}

curator_activate() {
  local backend
  backend="$(curator_resolve_backend)"
  case "$backend" in
    conda)
      local base; base="$(_curator_find_conda)"
      # shellcheck source=/dev/null
      source "$base/etc/profile.d/conda.sh"
      conda activate "$CURATOR_ENV_NAME" || return 1
      ;;
    uv)
      # shellcheck source=/dev/null
      source "$CURATOR_ROOT/.venv/bin/activate" || return 1
      ;;
    *)
      echo "[ERRO] Nem conda nem uv encontrados. Instale Miniforge ou uv (https://docs.astral.sh/uv/)."
      return 1
      ;;
  esac
  export CURATOR_ACTIVE_BACKEND="$backend"
  export PYTHONPATH="$CURATOR_ROOT/backend${PYTHONPATH:+:$PYTHONPATH}"
}

# Instala pacotes no ambiente ativo (uv pip quando disponível, senão pip).
curator_pip() {
  if [ "${CURATOR_ACTIVE_BACKEND:-}" = "uv" ] && command -v uv >/dev/null 2>&1; then
    uv pip install --python "$(command -v python)" "$@"
  else
    python -m pip install "$@"
  fi
}

curator_pip_uninstall() {
  if [ "${CURATOR_ACTIVE_BACKEND:-}" = "uv" ] && command -v uv >/dev/null 2>&1; then
    uv pip uninstall --python "$(command -v python)" "$@" || true
  else
    python -m pip uninstall -y "$@" || true
  fi
}
