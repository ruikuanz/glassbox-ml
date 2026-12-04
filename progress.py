import time

# progress messages for the slurm logs, shared by preprocessing.py, train.py and evaluate.py
# every line starts with the time, so the log shows how long each stage took

def log(message):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {message}", flush=True) # flush so the line reaches the log file right away

def format_duration(seconds):
    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m {seconds % 60:02d}s"
    return f"{seconds}s"
