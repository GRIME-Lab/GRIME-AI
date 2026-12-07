# GRIME AI — Release Process

This procedure creates a stable release of the `grime-ai` conda package and the
accompanying container image. Step 2 (tagging) is done with git on the command
line; every other step can be completed on the GitHub website.

> **Before you begin.** Everything you want included in the release must already
> be merged to `main`.

---

## Step 1 — Set the version

1. Open `src/GRIME_AI/version.py` on github.com.
2. Click the pencil icon to edit.
3. Change `SW_VERSION` only. Leave `RELEASE` alone.

   ```python
   SW_VERSION = "2.1.7.0"
   ```

4. Click **Commit changes**.
5. Choose "Create a new branch and start a pull request." Name the branch
   `release/2.1.7.0`.
6. Open the pull request, obtain approval, and merge to `main`.

> **Do not edit `RELEASE`.** It stays `"nightly"` in the repository permanently.
> CI overwrites it during the build.

## Step 2 — Tag the release

With `main` checked out and up to date with the Step 1 merge:

```
git checkout main
git pull
git tag v2.1.7.0
git push origin v2.1.7.0
```

Pushing the tag starts the Official Release workflow. Nothing else starts it.
`git tag` on its own only creates the tag locally; the push is what starts the
build.

> **Do not create the release on the Releases page.** The workflow creates the
> release page itself once the package and container are published, and it
> stops with an error if a release for the tag already exists.

> **Tag format.** The tag must match `SW_VERSION` exactly, with a leading `v`.
> A mismatch fails the build at the verification step.

## Step 3 — Watch the build

Open the **Actions** tab and follow the Official Release workflow. It runs three
jobs in order; each starts only if the one before it succeeded:

```
Release Conda Build
    Checkout
    Verify tag matches SW_VERSION
    Stamp RELEASE = "stable"
    Build and upload to main label
    Verify package is on the main label
Release Container Build
Publish GitHub Release
```

When Official Release succeeds, the **Push to Zenodo** workflow starts and
waits for approval in the `zenodo` environment. Approve it to archive the
release on Zenodo.

If **Verify tag matches SW_VERSION** fails, the tag and `SW_VERSION` disagree.
Correct `version.py`, not the guard, then redo the tag.

If **Build and upload to main label** or **Verify package is on the main label**
fails, the package did not reach anaconda.org. The upload is retried
automatically before the job fails, so a failure here usually means
anaconda.org was unavailable for several minutes or the `ANACONDA_TOKEN` secret
is no longer valid. See Troubleshooting.

## Step 4 — Verify the package

On anaconda.org, under the `grimelab` channel, the `main` label should read:

```
2.1.7.0
```

There must be no `.dev` suffix. If one appears, the stamp step did not run.
Delete any leftover `.dev` package carrying the same version number.

> **The `_0` in the filename is expected.** The package file is named
> `grime-ai-2.1.7.0-pyhd8ed1ab_0.tar.bz2`. The trailing `pyhd8ed1ab_0` is the
> conda *build string*, and the final number is the build number. It is not
> part of the version and is not a defect. Users never type it; `conda install
> grime-ai=2.1.7.0` is sufficient, and conda selects the highest build number
> automatically. The build number is `0` unless the same version is built again
> after it is already on anaconda.org, in which case the workflow uses the next
> number (`_1`, `_2`, ...).

## Step 5 — Bump for the next cycle

Repeat Step 1 with the next version number, for example `2.1.8.0`. Nightly
builds will then produce `2.1.8.0.devYYYYMMDDHHMM` and will no longer collide with
the released number.

---

## Troubleshooting — re-running a failed build

Use this when the tagged commit is correct and a job failed for an outside
reason, such as anaconda.org being unavailable or a network error.

1. Open the **Actions** tab and the Official Release run for the tag.
2. Click **Re-run failed jobs**, or **Re-run all jobs** if the conda job failed.

No new tag is needed. A re-run uses the workflow files from the tagged commit,
so a fix to a workflow file is not picked up this way; redo the tag instead.

## Troubleshooting — redoing a tag

Use this when the tag points at the wrong commit, or the commit has to change
(for example, a workflow fix). Do this only if nobody has downloaded the package
yet.

1. If the workflow already created a release page for the tag, open it on the
   Releases page and click **Delete**. Otherwise **Publish GitHub Release**
   fails on the rebuild.
2. Commit and push the fix to `main`.
3. Move the tag to the new commit and push it again:

   ```
   git checkout main
   git pull
   git tag -d v2.1.7.0
   git push origin :refs/tags/v2.1.7.0
   git tag v2.1.7.0
   git push origin v2.1.7.0
   ```

Once anyone has downloaded the package, do not reuse the number. Bump to the
next version instead.

---

## How it works

`version.py` holds two values:

- **`SW_VERSION`** — the version number. You edit this. The About box reads it.
- **`RELEASE`** — the build channel. Always `"nightly"` in the repository.

Nightly builds read `RELEASE` as committed and receive a `.dev` suffix from
`meta.yaml`. Release builds overwrite `RELEASE` to `"stable"` on the runner's own
copy of the files, so `meta.yaml` sees a non-nightly value and omits the suffix.
The runner is discarded afterward, which is why `main` is never modified.

The Anaconda label is always `main`. That is conda's name for the default bucket
and is unrelated to the `RELEASE` value. It is what allows users to install with
a plain `-c grimelab`.

---

*John E. Stranzl Jr., PhD — August 8, 2026; revised December 7, 2026*
