#!/bin/bash
# Script to push to GitHub repository
# First, create the repository manually at: https://github.com/new
# Repository name: 301

REPO_NAME="301"
GITHUB_USER="nailevr"
GITHUB_TOKEN=$(cat github_token.txt)

# Set remote if not already set
if ! git remote get-url origin >/dev/null 2>&1; then
    git remote add origin https://${GITHUB_USER}:${GITHUB_TOKEN}@github.com/${GITHUB_USER}/${REPO_NAME}.git
fi

# Push to GitHub
git branch -M main
git push -u origin main

echo "✅ Code pushed to GitHub successfully!"
echo "📦 Repository: https://github.com/${GITHUB_USER}/${REPO_NAME}"

