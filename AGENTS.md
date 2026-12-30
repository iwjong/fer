## Commit attribution

Keep human authors and co-authors intact. Do not add AI tools as authors or
co-authors, including in pull request text used for squash merges.
Before an authorized commit, run `sh .githooks/commit-msg --install` from the
repository root. Preserve existing hooks. Check outgoing commit trailers
before pushing and flag any remaining AI attribution for review.
