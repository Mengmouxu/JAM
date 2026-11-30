# Shared by the benchmark and CuRobo installers.
checkout_source() (
    local directory="$1" repository="$2" revision="$3"
    local top actual staging
    if [[ ! -e "$directory" && ! -L "$directory" ]]; then
        mkdir -p "$(dirname -- "$directory")"
        staging="$(mktemp -d "${directory}.clone.XXXXXX")"
        trap 'rm -rf -- "$staging"' EXIT
        git clone --quiet --filter=blob:none --no-checkout "$repository" "$staging"
        git -C "$staging" checkout --quiet --detach "$revision"
        mv -T -- "$staging" "$directory"
    fi
    top="$(git -C "$directory" rev-parse --show-toplevel)"
    actual="$(git -C "$directory" rev-parse HEAD)"
    if [[ "$(cd -- "$directory" && pwd -P)" != "$(cd -- "$top" && pwd -P)" || "$actual" != "$revision" ]]; then
        printf 'Expected a checkout at %s in %s. Existing files were preserved.\n' "$revision" "$directory" >&2
        exit 1
    fi
    printf 'Using %s at %s\n' "$directory" "$revision"
)
