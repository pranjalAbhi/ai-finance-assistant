FROM mcr.microsoft.com/devcontainers/python:1-3.12-bookworm

# Remove the unused Yarn APT source with the invalid signing key.
# Docker-in-Docker will install its own dependencies afterwards.
RUN rm -f /etc/apt/sources.list.d/yarn.list