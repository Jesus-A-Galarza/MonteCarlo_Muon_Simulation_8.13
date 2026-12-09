# Upload the project to GitHub

Extract the ZIP and use the inner folder `CosmicWatch-813` as your repository. This puts `README.md` at the repository root, alongside `analysis/`, `data/`, `notebook/`, and `paper/`.

## GitHub Desktop

1. Run `git init -b main` in the extracted folder, or create a local repository in that folder from GitHub Desktop.
2. Choose **File → Add Local Repository** and select `CosmicWatch-813`. Commit the files to `main` with a message such as `Add CosmicWatch experiment and analysis`.
3. Choose **Publish repository**. Set the repository name and visibility in the publish window.

GitHub Desktop adds the existing directory and publishes its commit history. [GitHub Desktop documentation](https://docs.github.com/en/desktop/adding-and-cloning-repositories/adding-an-existing-project-to-github-using-github-desktop)

## Git command line

Create an empty GitHub repository named `cosmicwatch-813`. From the extracted folder, replace `YOUR-USERNAME` with your GitHub username and run these commands.

```bash
git init -b main
git add .
git commit -m "Add CosmicWatch experiment and analysis"
git remote add origin https://github.com/YOUR-USERNAME/cosmicwatch-813.git
git push -u origin main
```

[Adding local code to GitHub](https://docs.github.com/en/repositories/creating-and-managing-repositories/adding-locally-hosted-code-to-github)

## GitHub website

Create a repository, open **Add file → Upload files**, and upload the **extracted contents**, keeping the folders intact. GitHub accepts up to 100 files per browser upload and 25 MiB per file. Use several batches and preserve the paths indicated by the upload preview. All files in this package fit under the per-file limit. [Uploading files in a browser](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)

## Add the final paper later

Upload the finished PDF to `paper/CosmicWatch_813_Five_Page_Summary.pdf` and link it from the root README. The existing [paper folder](../paper/) tracks the intended location.
