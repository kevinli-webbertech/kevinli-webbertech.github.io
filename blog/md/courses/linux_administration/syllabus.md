# Linux Administration Syllabus · 14-Week Course

**Goal:** Build enough breadth to configure, operate, and troubleshoot a Linux VM independently. Plan on 4–6 hours per week, including lessons, practice, and a short lab write-up. Basic computer literacy and access to a Linux VM are the prerequisites.

Start with an Ubuntu LTS VM. Use a second VM when a lab needs a separate client, and use an SELinux-enabled distribution for that part of Week 11. Use snapshots before changing storage, network, or access settings. Keep a lab notebook with the command you ran, what it showed, and how you verified the result.

## Weekly plan

| Week | Topic | Course material | Evidence of learning |
| --- | --- | --- | --- |
| 1 | Set up a Linux VM and take a baseline snapshot. | [Linux Introduction](/blog/html/courses/linux_administration/linux_intro.html), [Distributions](/blog/html/courses/linux_administration/linux_distro.html), [Ubuntu Tools](/blog/html/courses/linux_administration/ubuntu.html), [Window Managers](/blog/html/courses/linux_administration/linux_window_manager.html) | Record your distro, kernel, and VM configuration. |
| 2 | Navigate, search, and edit files. | [Command Cheatsheets](/blog/html/courses/linux_administration/cheatsheets/linux_command_cheatsheets.html), [Nano](/blog/html/courses/linux_administration/cheatsheets/editor_nano.html), [Vim](/blog/html/courses/linux_administration/cheatsheets/editor_vim.html) | Create a practice directory, find a file, filter a log, and edit a text file. |
| 3 | Understand the filesystem hierarchy and configuration. | [Linux Filesystem](/blog/html/courses/linux_administration/linux_filesystem.html), [/etc Directory](/blog/html/courses/linux_administration/cheatsheets/etc_dir.html) | Explain what belongs in `/etc`, `/var`, and `/home`. Find which filesystem backs each path. |
| 4 | Manage users, groups, and file access. | [Linux Accounts](/blog/html/courses/linux_administration/linux_accounts.html), [Permissions](/blog/html/courses/linux_administration/linux_permissions.html) | Create lab users and a shared directory. Verify which users can read and write. |
| 5 | Work with shell environments and packages. | [Linux Profiles](/blog/html/courses/linux_administration/linux_profiles.html), [Packages and Software](/blog/html/courses/linux_administration/package_software.html), [Shell Intro](/blog/html/courses/linux_administration/linux_shell_intro.html) | Explain `PATH` and package repositories. Install a package in the VM and verify its version. |
| 6 | Write a first Bash script. | [Shell Programming](/blog/html/courses/linux_administration/linux_shell_programming.html), [Shell Lab 1](/blog/html/courses/linux_administration/labs/linux_shell_lab1.html) | Run `bash -n`, then demonstrate the script on a sample input. |
| 7 | Process text and troubleshoot scripts. | [Linux Scripting](/blog/html/courses/linux_administration/linux_scripting.html), [Shell Lab 2](/blog/html/courses/linux_administration/labs/linux_shell_lab2.html), [Shell Lab 3](/blog/html/courses/linux_administration/labs/linux_shell_lab3.html) | Complete the CSV exercise and one Lab 3 exercise. Record normal and unexpected inputs. |
| 8 | Identify disks, partitions, and mounts. | [Linux Devices](/blog/html/courses/linux_administration/linux_devices.html), [Linux Storage](/blog/html/courses/linux_administration/storages.html), [Mounting NTFS Disk](/blog/html/courses/linux_administration/labs/mounting_ntfs_disk.html) | Inspect block devices and mount an NTFS practice disk. Record how you verified the mount. |
| 9 | Diagnose basic connectivity and use SSH. | [Linux Network](/blog/html/courses/linux_administration/linux_network.html), [SSH](/blog/html/courses/linux_administration/ssh.html) | Identify the interface, default route, and listening sockets. Connect between lab VMs. |
| 10 | Set up and verify file sharing. | [Setup Samba Server](/blog/html/courses/linux_administration/labs/setup_samba_server.html), [Mounting Samba Share](/blog/html/courses/linux_administration/labs/mounting_samba_share.html) | Verify access from a second lab VM and record what an unauthorized user can access. |
| 11 | Distinguish network and host access controls. | [Linux Firewall](/blog/html/courses/linux_administration/linux_firewall.html), [SELinux](/blog/html/courses/linux_administration/SELinux.html) | Check firewall and service status. On an SELinux-enabled VM, inspect a file context and explain its role. |
| 12 | Inspect processes, services, and logs. | [Linux Tools](/blog/html/courses/linux_administration/linux_tools.html), [Other Debugging Utilities](/blog/html/courses/linux_administration/linux_debugging_other.html), [Command Cheatsheets](/blog/html/courses/linux_administration/cheatsheets/linux_command_cheatsheets.html) | Diagnose a stopped test service using status, sockets, and journal output. |
| 13 | Compile, link, and debug a small C program. | [GCC](/blog/html/courses/linux_administration/gcc.html), [LD](/blog/html/courses/linux_administration/ld.html), [GDB](/blog/html/courses/linux_administration/gdb.html) | Identify the compile and link steps. Set a breakpoint and inspect one variable. |
| 14 | Apply the course skills to a fresh VM. | [GPU lab (optional)](/blog/html/courses/linux_administration/labs/gpu.html) | Complete the capstone and demonstrate the verification steps. Use the GPU lab as an extension if you have suitable hardware. |

## Progress checks

- **After Week 7:** From a clean shell, create a practice directory, set permissions, and produce a short report from a sample file with a Bash script.
- **After Week 11:** Explain how to distinguish a routing problem, a blocked port, and a host-side permission problem. Show the commands you would use to check each.
- **Week 14 capstone:** On a fresh VM, provision a user and shared directory, configure and verify SSH or Samba from a test client, and write a Bash status report that records disk usage and service state. Submit a short runbook with setup, verification, troubleshooting, and rollback steps.

For a shorter path, see the [2–3-week intensive syllabus](/blog/html/courses/linux_administration/syllabus_intensive.html).
