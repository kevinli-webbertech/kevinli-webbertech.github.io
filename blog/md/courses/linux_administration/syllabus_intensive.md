# Linux Administration Syllabus · 2–3-Week Intensive

**Goal:** Get comfortable with the command line and learn to configure and diagnose a small Linux VM. Aim for ten focused sessions of roughly 1.5–2.5 hours. Schedule five sessions per week for two weeks, or spread them across three weeks to leave time to repeat labs and troubleshoot.

Start with an Ubuntu LTS VM and a snapshot. Use a second VM or another lab client for the remote access exercise. Keep a one-page command log. Spend most of each session on the exercise, then repeat its verification steps from memory.

## Core sessions

| Session | Focus | Course material | Finish when you can |
| --- | --- | --- | --- |
| 1 | Set up and identify the VM | [Linux Introduction](/blog/html/courses/linux_administration/linux_intro.html), [Distributions](/blog/html/courses/linux_administration/linux_distro.html) | Start the VM and identify the distro and kernel. |
| 2 | Navigate, search, and edit | [Command Cheatsheets](/blog/html/courses/linux_administration/cheatsheets/linux_command_cheatsheets.html), [Nano](/blog/html/courses/linux_administration/cheatsheets/editor_nano.html) | Find a file, filter a log, and make and verify a small edit. |
| 3 | Files, users, and permissions | [Filesystem](/blog/html/courses/linux_administration/linux_filesystem.html), [Accounts](/blog/html/courses/linux_administration/linux_accounts.html), [Permissions](/blog/html/courses/linux_administration/linux_permissions.html) | Confirm that the intended user can read or write a test file. |
| 4 | Packages and the shell | [Packages](/blog/html/courses/linux_administration/package_software.html), [Profiles](/blog/html/courses/linux_administration/linux_profiles.html), [Shell Intro](/blog/html/courses/linux_administration/linux_shell_intro.html) | Identify the package manager, locate a command, and explain how the shell finds it. |
| 5 | Bash practice | [Shell Programming](/blog/html/courses/linux_administration/linux_shell_programming.html), [Shell Lab 1](/blog/html/courses/linux_administration/labs/linux_shell_lab1.html) | Write and validate a small script with a normal test case. |
| 6 | Process text with Bash | [Shell Lab 2](/blog/html/courses/linux_administration/labs/linux_shell_lab2.html) | Extract the requested CSV fields and verify the output against the input. |
| 7 | Check storage, networking, and remote access | [Linux Storage](/blog/html/courses/linux_administration/storages.html), [Linux Network](/blog/html/courses/linux_administration/linux_network.html), [SSH](/blog/html/courses/linux_administration/ssh.html) | Distinguish filesystem capacity from directory usage, identify the default route, and connect from a lab client. |
| 8 | Diagnose a service | [Linux Firewall](/blog/html/courses/linux_administration/linux_firewall.html), [Linux Tools](/blog/html/courses/linux_administration/linux_tools.html), [Command Cheatsheets](/blog/html/courses/linux_administration/cheatsheets/linux_command_cheatsheets.html) | Use service status, journal output, and socket information to explain a failed test connection. |
| 9 | Build a mini-capstone | [Shell Programming](/blog/html/courses/linux_administration/linux_shell_programming.html), [SSH](/blog/html/courses/linux_administration/ssh.html) | Set up a test user, verify remote access, and write a script that reports disk space and service status. |
| 10 | Rebuild and verify | Use your notes and return to the lessons for any step you cannot reproduce. | Restore a clean snapshot, repeat the setup, and record how you verified it. |

## If you have a third week

Repeat your weakest core session and choose one extension that matches your goal. For file services, pair [Setup Samba Server](/blog/html/courses/linux_administration/labs/setup_samba_server.html) with [Mounting Samba Share](/blog/html/courses/linux_administration/labs/mounting_samba_share.html). For host security, work through [SELinux](/blog/html/courses/linux_administration/SELinux.html) on an SELinux-enabled VM. For development, use [GCC](/blog/html/courses/linux_administration/gcc.html), [LD](/blog/html/courses/linux_administration/ld.html), and [GDB](/blog/html/courses/linux_administration/gdb.html) in that order.

The [14-week syllabus](/blog/html/courses/linux_administration/syllabus.html) includes more time for storage labs, debugging, and a larger capstone.
