#!/bin/bash
# diag and host branches may only add their own files. engram may change the engine.
set -euo pipefail
cd "$(dirname "$0")/.."
bad=0
check() {
    local branch=$1 allowed=$2 f
    git rev-parse -q --verify "$branch" >/dev/null || { echo "$branch is missing here"; bad=1; return; }
    git merge-base --is-ancestor prod "$branch" || { echo "$branch lacks the latest prod"; bad=1; }
    while read -r f; do
        [[ $f =~ $allowed ]] || { echo "$branch must not change $f"; bad=1; }
    done < <(git diff --name-only prod "$branch")
}
git merge-base --is-ancestor main prod || { echo "main is not part of prod"; bad=1; }
check diag '^bench/rx6700/'
check engram '.'
for host in $(git for-each-ref --format='%(refname:short)' 'refs/heads/host-*'); do
    check "$host" "^host/${host#host-}/"
done
((bad)) || echo "branches OK"
exit "$bad"
