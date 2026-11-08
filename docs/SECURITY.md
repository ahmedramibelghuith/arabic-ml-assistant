# Credential cleanup

## Local cleanup completed on 8 November 2026

Two distinct Google API keys appeared in three historical notebook occurrences. Their values were replaced throughout all locally available Git refs using the official git-filter-repo v2.47.0 replacement mode. Commit IDs changed. Old local objects were pruned, the working changes were preserved, and the remotes were restored. The branch containing this document includes the cleaned history; verify the remote branch and CI after publication.

After cleanup, all 217 remaining local Git objects, including unreachable objects, passed the credential-pattern scan and `git fsck --full` passed. This confirms absence of the supported credential patterns in that local object set, not that the credentials have been revoked or every possible secret type has been detected.

Run these checks before committing/sharing:

```bash
python tools/check_repository.py
python tools/check_history.py
git fsck --full
```

## Revocation must be completed by the credential owner

There is no authenticated Google Cloud key-administration access in this workspace. Revocation has not been verified. An acknowledgement in chat is not evidence that keys were deleted.

1. Open [Google Cloud Credentials](https://console.cloud.google.com/apis/credentials) in the project that owns each exposed Gemini/Google API key. If needed, locate its project through [Google AI Studio API keys](https://aistudio.google.com/api-keys).
2. Delete/revoke both old keys, checking every owning project. Do not reuse an exposed key and do not paste keys into chat or issues.
3. Check API usage/billing for unexpected activity. Create replacement credentials only if Gemini augmentation is needed, restrict them to the required API, and supply them through environment variables.
4. Confirm deletion in the owning account. Do not test whether the old keys still work by making model calls from this repository.

See [Google's API-key management instructions](https://cloud.google.com/docs/authentication/api-keys#delete). Local redaction cannot revoke a remotely issued credential.

## Publishing the rewritten history

Local cleanup does not erase the original commits on `origin`, the separate `upstream` repository, forks, pull-request refs, caches, or anyone else's clone. No remote refs were fetched during cleanup, so server-only branches/tags were not inspected.

Before replacing GitHub history:

- Confirm both keys have been revoked and coordinate with collaborators to pause pushes.
- Review and commit the current improvements/documentation after running the checks. Check `git status` so generated artifacts and credentials are not accidentally included.
- Inspect all branches/tags on the remote. If they contain additional old refs, clean those as well before declaring the remote purged. Do not merge the old remote history into the cleaned branch.
- Publish the rewritten branch with an explicit force-with-lease against the old server tip after verifying that tip. Do not use a blind mirror push; it can overwrite unrelated remote branches. Publish only the intended cleaned refs and verify the resulting server tip.
- Have collaborators re-clone rather than merge/re-push contaminated history. The upstream repository belongs to a separate origin project and must be cleaned by its owner if it retains the keys.
- Follow [GitHub's sensitive-data removal procedure](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository) for cached/pull-request references and support requests where applicable.

CI scans the checked-out history and tracked text for common Google/Hugging Face/AWS/private-key patterns without printing matches. It is not a general-purpose secret detector. `.env` and model/run artifacts are ignored; `.env.example` contains names only and is not automatically loaded.
