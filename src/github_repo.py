"""
github_repo.py - Clone and manage GitHub repositories for indexing.

Provides:
- clone_github_repo(): Clone a GitHub repo to a local directory
- get_repo_from_url(): Parse GitHub URL and extract owner/repo
- cleanup_repo(): Remove cloned repo directory
"""

import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Optional, Tuple
import requests


def parse_github_url(url: str) -> Optional[Tuple[str, str, str]]:
    """
    Parse a GitHub URL and extract owner, repo, and branch.
    
    Supports formats:
    - https://github.com/owner/repo
    - https://github.com/owner/repo.git
    - https://github.com/owner/repo/tree/branch
    - owner/repo (short form)
    
    Returns:
        Tuple of (owner, repo, branch) or None if parsing fails
        Default branch is 'main' if not specified
    """
    url = url.strip()
    
    # Remove .git suffix if present (only the literal '.git' at the end)
    if url.endswith('.git'):
        url = url[:-4]
    
    # Handle short form: owner/repo
    if '/' in url and 'github.com' not in url:
        parts = url.split('/')
        if len(parts) >= 2:
            return (parts[0], parts[1], 'main')
        return None
    
    # Extract from full URL
    # Match owner, then repo (greedy up to /tree or end), then optional branch
    match = re.match(
        r'https?://github\.com/([^/]+)/([^/]+)(?:/tree/([^/]+))?',
        url
    )
    
    if match:
        owner = match.group(1)
        repo = match.group(2)
        branch = match.group(3) or 'main'
        return (owner, repo, branch)
    
    return None


def clone_github_repo(
    url: str,
    target_dir: Optional[str] = None,
    branch: str = 'main'
) -> Path:
    """
    Clone a GitHub repository to a local directory.
    
    Uses GitHub's zip download feature for portability (no git required).
    
    Args:
        url: GitHub repository URL or owner/repo
        target_dir: Local directory to clone into (default: temp directory)
        branch: Branch to clone (default: 'main')
    
    Returns:
        Path to the cloned repository
    
    Raises:
        ValueError: If URL cannot be parsed
        RuntimeError: If download or extraction fails
    """
    parsed = parse_github_url(url)
    if not parsed:
        raise ValueError(f"Invalid GitHub URL: {url}")
    
    owner, repo, parsed_branch = parsed
    
    # Use provided branch parameter, or the parsed one, or default to 'main'
    branch = branch or parsed_branch or 'main'
    
    # Create target directory if not provided
    if target_dir is None:
        target_dir = tempfile.mkdtemp(prefix=f"ripple_{owner}_{repo}_")
    else:
        os.makedirs(target_dir, exist_ok=True)
    
    # GitHub zip download URL (using codeload for direct zip access)
    zip_url = f"https://codeload.github.com/{owner}/{repo}/zip/refs/heads/{branch}"
    
    try:
        # Download the zip file
        response = requests.get(zip_url, stream=True, timeout=30)
        response.raise_for_status()
        
        # Save to temp zip file
        zip_path = os.path.join(target_dir, f"{repo}.zip")
        with open(zip_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        # Extract the zip file
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(target_dir)
        
        # Remove the zip file
        os.remove(zip_path)
        
        # The extracted directory has format: repo-branch
        extracted_dir = os.path.join(target_dir, f"{repo}-{branch}")
        
        return Path(extracted_dir)
        
    except Exception as e:
        # Clean up on error
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir, ignore_errors=True)
        
        # Provide more helpful error message
        error_msg = str(e)
        if "404" in error_msg:
            # Repository not found - suggest checking the URL
            raise RuntimeError(
                f"Repository not found: {owner}/{repo}\n"
                f"Please verify the repository exists and is public.\n"
                f"URL: https://github.com/{owner}/{repo}"
            )
        else:
            raise RuntimeError(f"Failed to clone repository: {e}")


def cleanup_repo(repo_path: Path) -> None:
    """
    Remove a cloned repository directory.
    
    Args:
        repo_path: Path to the repository directory
    """
    if repo_path.exists():
        shutil.rmtree(repo_path, ignore_errors=True)


if __name__ == "__main__":
    # Test the module
    print("Testing GitHub repo cloning...")
    
    # Test parsing
    test_urls = [
        "https://github.com/mistralai/platform-docs-public",
        "https://github.com/mistralai/platform-docs-public/tree/main",
        "mistralai/platform-docs-public",
        "https://github.com/mistralai/platform-docs-public.git",
    ]
    
    for url in test_urls:
        parsed = parse_github_url(url)
        print(f"  {url} -> {parsed}")
    
    # Test cloning (commented out to avoid actual download)
    # repo_path = clone_github_repo("https://github.com/mistralai/platform-docs-public")
    # print(f"  Cloned to: {repo_path}")
    # cleanup_repo(repo_path)
