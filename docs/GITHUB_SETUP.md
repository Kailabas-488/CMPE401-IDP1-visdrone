# GitHub setup for a first-time user (VS Code)

The goal: this folder becomes a **private** GitHub repository, and you save a
snapshot ("commit") after each piece of work. The commit history is part of the
evidence of progress, so small regular commits are better than one upload at
the end.

## 1. One-time setup (about 10 minutes)

1. Create an account at <https://github.com> if you do not have one.
2. Check that Git is installed: open **Terminal** on the Mac and run
   `git --version`. If macOS offers to install the Command Line Developer
   Tools, accept.
3. Tell Git who you are (use the email of your GitHub account):

   ```bash
   git config --global user.name "Your Name"
   git config --global user.email "you@example.com"
   ```

## 2. Publish the folder (about 2 minutes)

1. In VS Code: **File → Open Folder** and choose `visdrone-yolo26`.
2. Click the **Source Control** icon in the left bar (the branching symbol).
3. Click **Publish to GitHub**. Sign in when VS Code asks.
4. Choose **Publish to GitHub private repository** and set the name to
   `CMPE401-IDP1-visdrone`.

VS Code creates the repository, makes the first commit and uploads it. The
`.gitignore` file already keeps model weights, datasets and course documents
out of the repository.

## 3. Saving work (every time)

1. Open **Source Control**. Changed files are listed there.
2. Type a short message that says what changed, for example
   `Add baseline results and loss curves`.
3. Click **Commit**, then **Sync Changes**.

Commit at least at these points:

| When | Example message |
|---|---|
| Pipeline smoke test passes | `Verify pipeline with smoke test` |
| Baseline finished and exported | `Add Part I baseline results` |
| Loss analysis written | `Add Part II fitting analysis` |
| Each experiment group finished | `Add Part III resolution experiments` |
| Each improvement cycle | `Add Part IV cycle 1: P2 head` |
| Version comparison | `Add Part V YOLO11 comparison` |
| README updated | `Update README with key findings` |

## 4. At submission

- **Give the instructor access** to the private repository: on GitHub open the
  repository → **Settings → Collaborators → Add people**. Or make it public:
  **Settings → General → Danger Zone → Change visibility**.
- **Trained weights** are too large for normal commits. Attach the final
  `best.pt` files to a GitHub **Release** (repository page → Releases → Draft a
  new release → attach files), and link the release from the README.

## Things that go wrong

| Message | Fix |
|---|---|
| "Make sure you configure your user.name and user.email" | Run the two `git config` commands in step 1. |
| A file over 100 MB is rejected | It is probably a weight file. Do not commit it: check that it ends in `.pt` so `.gitignore` catches it. |
| "Sync Changes" asks to pull first | Click it. It only happens if the repository was changed somewhere else. |
