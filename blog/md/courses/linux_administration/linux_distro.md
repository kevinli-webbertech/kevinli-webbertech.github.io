# Linux Distributions

A Linux distribution, or **distro**, combines the Linux kernel with system utilities, a package manager, and a collection of software. Distributions differ in what they include, where their packages come from, and how frequently those packages change.

## What to compare

- **Package manager.** Installs and updates software from repositories and handles dependencies. Debian and Ubuntu use APT, Fedora and modern RHEL use DNF, and Arch uses Pacman.
- **Release model.** Fixed releases group major changes into versions and receive updates for a defined support period. Rolling releases deliver newer packages continuously through regular updates.
- **Purpose.** A desktop distribution prioritizes everyday use, a server distribution emphasizes predictable maintenance, and a specialized distribution serves a particular workload.

## Compare common distributions

| Distribution | Package manager | What it is used for |
| --- | --- | --- |
| Debian | APT | General-purpose systems and servers. Debian Stable favors predictable updates. |
| Ubuntu | APT | Desktops and servers. Based on Debian and available in long-term support (LTS) releases. |
| Linux Mint, elementary OS, and Zorin OS | APT | Desktop-focused options. The main Linux Mint edition, elementary OS, and Zorin OS are based on Ubuntu. Linux Mint also offers a Debian edition. |
| Fedora | DNF | Workstations and development environments that benefit from newer software on a regular release schedule. |
| Red Hat Enterprise Linux (RHEL) | DNF | Enterprise systems with a published lifecycle and commercial support options. |
| CentOS Stream | DNF | A community distribution that tracks development of the next minor RHEL release. |
| Arch Linux and Manjaro | Pacman | Rolling-release systems. Arch offers more control over setup, while Manjaro offers preconfigured desktop editions. |
| openSUSE Leap and Tumbleweed | Zypper | Leap follows a fixed release schedule. Tumbleweed follows a rolling release model. |
| Solus | eopkg | An independent rolling-release distribution focused on desktop use. |
| Alpine Linux | apk | A small distribution for minimal systems and containers, built around musl libc and BusyBox. |
| Kali Linux | APT | A Debian-based distribution for security testing and digital forensics. |

The original **CentOS Linux** has reached end of life. **CentOS Stream** is a separate distribution that sits upstream of RHEL. [CentOS Project comparison](https://www.centos.org/cl-vs-cs/)

## Choose one for practice

- **First Linux lab:** Start with Ubuntu LTS in a virtual machine. Use the same distribution as your lab instructions when they specify one.
- **Enterprise administration:** Use RHEL or CentOS Stream to become familiar with DNF and the Red Hat ecosystem.
- **Compare update models:** Try openSUSE Leap and Tumbleweed to see how fixed and rolling releases differ. [openSUSE distribution guide](https://doc.opensuse.org/documentation/tumbleweed/pick_an_image/)

Once you have a distribution running, practice basic commands and file navigation in the [Linux Command Cheatsheets](/blog/html/courses/linux_administration/cheatsheets/linux_command_cheatsheets.html).
