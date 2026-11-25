"""Tools that provide code execution features"""

import asyncio
import os
from typing import Optional

# ILS: run commands through a real shell. Upstream splits the command with
# shlex and execs it directly, so `cd`, pipes, `&&`, redirects, globs and
# $VARS silently fail (e.g. "No such file or directory: 'cd'").
SHELL = os.environ.get("ILS_ASSISTANT_SHELL", "/bin/bash")


async def bash(command: str, timeout: Optional[int] = None) -> str:
    """Executes a command in a bash shell and returns the result.

    The command runs via `bash -c`, so shell syntax works: `cd`, pipes,
    `&&`/`||`, redirects, globs and environment variables. Each call starts
    a fresh shell in the user's home directory; chain commands with `&&`
    (e.g. `cd data && ls`) when they depend on each other.

    Args:
        command: The bash command to execute
        timeout: Optional timeout in seconds

    Returns:
        The command output (stdout and stderr combined)
    """

    proc = await asyncio.create_subprocess_exec(
        SHELL,
        "-c",
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        cwd=os.path.expanduser("~"),
    )

    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return f"Command timed out after {timeout} seconds"

    output = stdout.decode("utf-8", errors="replace")

    if proc.returncode != 0:
        return f"Command failed with exit code {proc.returncode}:\n{output}".rstrip()

    return output if output else "Command executed successfully with no output."


toolkit = [bash]
