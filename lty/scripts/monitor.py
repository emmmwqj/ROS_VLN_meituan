#!/usr/bin/env python3
import rospy
import psutil
import subprocess
import re

def get_gpu_stats():
    try:
        # 调用 nvidia-smi，只取显存和利用率
        result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            encoding="utf-8"
        )
        lines = result.strip().split("\n")
        gpus = []
        for idx, line in enumerate(lines):
            mem_used, mem_total, util = [int(x) for x in line.split(",")]
            gpus.append(f"GPU{idx}: {util}% | Mem {mem_used}/{mem_total} MiB")
        return gpus
    except Exception as e:
        return [f"GPU info error: {e}"]

def monitor_system():
    rospy.init_node("system_monitor", anonymous=True)
    rate = rospy.Rate(1)  # 1Hz

    while not rospy.is_shutdown():
        # CPU 总占用
        cpu_percent = psutil.cpu_percent(interval=None)

        # GPU 信息
        gpu_info_list = get_gpu_stats()

        # 占用最高的进程
        processes = []
        for p in psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_percent']):
            try:
                processes.append(p.info)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue

        top_processes = sorted(processes, key=lambda x: x['cpu_percent'], reverse=True)[:3]
        process_info_str = " | ".join(
            [f"PID {p['pid']} {p['name']} CPU {p['cpu_percent']:.1f}% MEM {p['memory_percent']:.1f}%"
             for p in top_processes]
        )

        rospy.loginfo(f"CPU {cpu_percent:.1f}% | {'; '.join(gpu_info_list)} | Top Proc: {process_info_str}")
        rate.sleep()

if __name__ == "__main__":
    try:
        monitor_system()
    except rospy.ROSInterruptException:
        pass
