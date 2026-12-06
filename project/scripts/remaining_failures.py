# 中文阅读说明：实验子进程错误分类
# 输入/输出：记录命令日志，把明确GPU OOM与其他执行错误区分开。
# 核对重点：继续OOM只跳过该项，其他错误仍需停止并定位。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Record subprocess output and distinguish GPU OOM from unrelated failures."""
import subprocess
import sys


class GpuOutOfMemory(subprocess.CalledProcessError):
    pass


# 识别明确GPU显存耗尽；不能把任意异常都归为可忽略OOM。
def is_gpu_oom(line):
    text = line.lower()
    return (
        "cuda out of memory" in text
        or "cuda_error_out_of_memory" in text
        or "cuda error: out of memory" in text
        or ("oom when allocating tensor" in text and ("gpu" in text or "cuda" in text))
    )


# 保存子进程日志并检查退出状态，让错误向上层调度器传播。
def run_command(command, cwd, log_path):
    oom = False
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            list(map(str, command)),
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
                oom = oom or is_gpu_oom(line)
            code = proc.wait()
        except BaseException:
            proc.terminate()
            proc.wait()
            raise
        finally:
            proc.stdout.close()
    if code:
        # Defense subprocesses redirect their TF/Torch output into commands.log.
        # Inspect only this attempt's log, never an older task's diagnostic.
        args = list(map(str, command))
        if not oom and any(arg.endswith("run_defense.py") for arg in args) and "--output" in args:
            from pathlib import Path

            nested = Path(args[args.index("--output") + 1]) / "commands.log"
            if nested.is_file():
                with nested.open(encoding="utf-8", errors="replace") as stream:
                    oom = any(is_gpu_oom(line) for line in stream)
        error = GpuOutOfMemory if oom else subprocess.CalledProcessError
        raise error(code, command, output="See " + str(log_path))
