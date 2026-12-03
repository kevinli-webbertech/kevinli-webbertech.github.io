# In-Class Lab: Install Docker Desktop and Run Ubuntu Linux

## Overview

In this lab, you will install Docker Desktop on a Windows 11 or Mac computer, verify that Docker works, and create a reusable Ubuntu 24.04 LTS Linux container.

> **Important:** A Docker container is not a complete virtual machine. It shares the host computer's kernel through Docker Desktop and does not include a graphical desktop. The Ubuntu image provides a real Ubuntu command-line user space that is ideal for practicing Linux commands and installing software.

## Learning objectives

By the end of the lab, you will be able to:

- Install and start Docker Desktop.
- Verify the Docker installation from a terminal.
- Download the official Ubuntu 24.04 LTS image.
- Create, exit, stop, restart, and enter an Ubuntu container.
- Install common command-line tools inside the container.

## What you need

- A Windows 11 or supported Mac computer.
- At least 4 GB of RAM; 8 GB or more is recommended for class work.
- About 5 GB of free disk space.
- An internet connection.
- Permission to install applications. Ask your instructor or IT support if the computer is managed.

---

## Step 1 - Install Docker Desktop

Complete the section for your computer.

### Option A - Windows 11

Docker Desktop normally uses Windows Subsystem for Linux 2 (WSL 2) to run Linux containers.

1. Open **Windows Terminal** or **PowerShell**.
2. Check that WSL is installed and current:

   ```powershell
   wsl --version
   wsl --update
   ```

3. If Windows reports that WSL is not installed, open PowerShell as Administrator and run:

   ```powershell
   wsl --install
   ```

4. Restart Windows if prompted. Hardware virtualization must be enabled. On many computers it is already enabled; if Docker later reports a virtualization error, ask your instructor or IT support before changing BIOS/UEFI settings.
5. Go to the official [Docker Desktop for Windows installation page](https://docs.docker.com/desktop/setup/install/windows-install/).
6. Download Docker Desktop and run `Docker Desktop Installer.exe`.
7. Use the recommended **per-user** installation. When asked for a backend, select **WSL 2**.
8. Start **Docker Desktop** from the Start menu. Accept the terms when prompted and wait until Docker Desktop reports that the engine is running.
9. In Docker Desktop, open **Settings > General** and confirm that the WSL 2 based engine is enabled, if that option is shown.

### Option B - macOS

1. Select the **Apple menu > About This Mac** and note whether the computer has an Apple chip (M-series) or an Intel processor.
2. Go to the official [Docker Desktop for Mac installation page](https://docs.docker.com/desktop/setup/install/mac-install/).
3. Download the correct installer for **Apple silicon** or **Intel**.
4. Open `Docker.dmg` and drag the Docker icon into **Applications**.
5. Open **Applications > Docker**. Approve any macOS permission prompts and accept the terms when prompted.
6. Wait until Docker Desktop reports that the engine is running.

### Verify Docker Desktop

Open PowerShell/Windows Terminal on Windows or Terminal on macOS. Run:

```bash
docker version
docker run --rm hello-world
```

The first command should show both **Client** and **Server** information. The second command downloads a small test image and prints a success message.

**Checkpoint 1:** Show the instructor the `Hello from Docker!` message.

---

## Step 2 - Download and start Ubuntu Linux

Keep Docker Desktop running. Use the same terminal for the commands below.

### 2.1 Download the official Ubuntu image

```bash
docker pull ubuntu:24.04
```

The tag `24.04` selects the Ubuntu 24.04 Long Term Support release instead of relying on a changing default tag.

Confirm that the image is available:

```bash
docker image ls ubuntu
```

### 2.2 Create a named Ubuntu container

```bash
docker run -it --name intro-it-ubuntu ubuntu:24.04 bash
```

What the command means:

- `docker run` creates and starts a new container.
- `-it` gives you an interactive terminal.
- `--name intro-it-ubuntu` assigns an easy-to-remember name.
- `ubuntu:24.04` is the image used to create the container.
- `bash` starts the Bash shell.

Your prompt should change to something similar to:

```text
root@a1b2c3d4e5f6:/#
```

You are now working **inside Ubuntu** as the container's `root` user.

### 2.3 Inspect the Ubuntu environment

Run these commands inside the container:

```bash
cat /etc/os-release
uname -a
pwd
whoami
ls -la
```

Notice that `/etc/os-release` identifies Ubuntu, while `uname -a` reports the Linux kernel supplied through Docker Desktop.

### 2.4 Install useful command-line tools

The official Ubuntu image is intentionally small. Add a practical set of tools:

```bash
apt update
apt install -y nano curl wget git iputils-ping less tree sudo
```

Test two of the tools:

```bash
git --version
curl --version
```

### 2.5 Create a file and confirm persistence

Still inside Ubuntu, run:

```bash
mkdir -p /classwork
echo "My first Ubuntu container" > /classwork/hello.txt
cat /classwork/hello.txt
```

Exit the container:

```bash
exit
```

The container stops when the Bash process exits, but it is not deleted. Verify its status on the host computer:

```bash
docker ps -a
```

Restart the same container and reconnect to it:

```bash
docker start -ai intro-it-ubuntu
```

Confirm that your file is still present:

```bash
cat /classwork/hello.txt
```

**Checkpoint 2:** Show the instructor the saved sentence after restarting the container.

---

## Daily-use command guide

Run these commands from the host terminal, not from inside Ubuntu.

| Goal | Command |
| --- | --- |
| Show running containers | `docker ps` |
| Show all containers | `docker ps -a` |
| Start and enter the class container | `docker start -ai intro-it-ubuntu` |
| Open another shell while it is running | `docker exec -it intro-it-ubuntu bash` |
| Stop it from the host terminal | `docker stop intro-it-ubuntu` |
| Show downloaded images | `docker image ls` |

To leave Ubuntu, type `exit`. Keep using the named container so that installed packages and files remain available for later labs.

## Optional cleanup - only after the course

The following commands permanently remove the class container and then the downloaded image. Do not run them if you need your work.

```bash
docker rm -f intro-it-ubuntu
docker image rm ubuntu:24.04
```

## Troubleshooting

### `docker` is not recognized or command not found

- Confirm that Docker Desktop is installed and running.
- Close and reopen the terminal after installation.
- Restart the computer if the installer requested it.

### Cannot connect to the Docker daemon or Docker engine

- Start Docker Desktop and wait for the engine to become ready.
- On Windows, confirm that Docker Desktop is using Linux containers and the WSL 2 backend.

### WSL or virtualization error on Windows 11

- Run `wsl --update`, restart Windows, and try again.
- Confirm that virtualization is enabled in Task Manager under **Performance > CPU**.
- On a school-managed computer, contact the instructor or IT support instead of changing BIOS/UEFI settings yourself.

### Container name is already in use

The container probably already exists. Re-enter it with:

```bash
docker start -ai intro-it-ubuntu
```

### `apt` cannot download packages

- Check the host computer's internet connection.
- Confirm that Docker Desktop is running.
- Try `apt update` again. School VPNs, proxies, or firewalls may require IT assistance.

## Exit ticket

Answer these questions before leaving class:

1. What is the difference between a Docker image and a Docker container?
2. Why did we assign the name `intro-it-ubuntu`?
3. Which command starts the existing container and attaches your terminal to it?
4. Where did you save the persistent practice file?

## Official references

- [Install Docker Desktop on Windows](https://docs.docker.com/desktop/setup/install/windows-install/)
- [Docker Desktop WSL 2 backend](https://docs.docker.com/desktop/features/wsl/)
- [Install Docker Desktop on Mac](https://docs.docker.com/desktop/setup/install/mac-install/)
- [Run containers with Docker](https://docs.docker.com/engine/containers/run/)
- [Official Ubuntu image on Docker Hub](https://hub.docker.com/_/ubuntu)

---

[Download the printable PDF version](docker_ubuntu_lab.pdf)
