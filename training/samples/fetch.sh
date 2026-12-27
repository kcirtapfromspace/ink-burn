#!/bin/sh
# Fetches the sample rows the trainer's tests read: two rows of the three-scroll training set
# (one of them the fixed PHerc0841 holdout), its data.json, and two rows of the other-scroll
# set, each at the revision the model's release pinned. About 0.3 GB.
# The three-scroll set asks for a free Hugging Face login and for its terms to be accepted, on
# https://huggingface.co/datasets/paranke/vesuvius-814-841-9b-studio-training-data
# Do that once, then give a read token (https://huggingface.co/settings/tokens):
#   HF_TOKEN=... sh fetch.sh
# Every file is checked against the size and SHA-256 in fetched.tsv beside this script; a
# file already here and right is not fetched again.
# usage: fetch.sh [folder, default: this script's folder]
# The data are CC BY-NC 4.0 (see NOTICE.md at the repository root) and are not part of this
# repository.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
target=${1:-$here}
list=$here/fetched.tsv
mkdir -p "$target"

if command -v sha256sum > /dev/null 2>&1; then
    hash_of() { sha256sum "$1" | cut -d ' ' -f 1; }
else
    hash_of() { shasum -a 256 "$1" | cut -d ' ' -f 1; }
fi
right() { # <file> <bytes> <sha-256>
    [ -f "$1" ] && [ "$(wc -c < "$1" | tr -d ' ')" = "$2" ] && [ "$(hash_of "$1")" = "$3" ]
}

# The token goes to curl on its standard input, so it is not in the list of processes. curl does
# not pass it on when Hugging Face redirects to another host.
get() { # <url> <file>
    if [ -n "${HF_TOKEN:-}" ]; then
        printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" | curl -fsSL --retry 3 -K - -o "$2" "$1"
    else
        curl -fsSL --retry 3 -o "$2" "$1"
    fi
}

fetched=0; kept=0
while IFS="$(printf '\t')" read -r url bytes sha; do
    [ -n "$url" ] || continue
    case "$url" in
        local-copy:*)
            # The release's mixture, kept in this repository under training/config.
            file=$target/release/studio-multiscroll-cpt-20261023/mixture.json
            source=$here/../${url#local-copy:}
            ;;
        *vesuvius-814-841-9b-studio-training-data/resolve/*) folder=release; source= ;;
        *vesuvius-expanded9-training-data/resolve/*) folder=expanded9; source= ;;
        *) echo "fetch: a line of fetched.tsv names neither dataset: $url" >&2; exit 2 ;;
    esac
    if [ -z "${source:-}" ]; then
        rest=${url#*/resolve/}      # <revision>/<path in the dataset>
        file=$target/$folder/${rest#*/}
    fi
    if right "$file" "$bytes" "$sha"; then kept=$((kept + 1)); continue; fi
    mkdir -p "$(dirname "$file")"
    if [ -n "${source:-}" ]; then
        cp "$source" "$file.part"
    else
        get "$url" "$file.part" || {
            echo "fetch: could not get $url" >&2
            [ "$folder" != release ] || echo "fetch: this dataset needs a login: accept its terms on its page and set HF_TOKEN (see the head of this script)" >&2
            exit 1
        }
    fi
    if ! right "$file.part" "$bytes" "$sha"; then
        echo "fetch: $url is not the $bytes bytes with SHA-256 $sha" >&2
        exit 1
    fi
    mv "$file.part" "$file"
    fetched=$((fetched + 1))
done < "$list"
[ "$target" = "$here" ] || cp "$list" "$target/fetched.tsv"
echo "samples in $target: $fetched fetched, $kept already there"
