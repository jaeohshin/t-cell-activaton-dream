#!/bin/bash
scontrol update JobId=496026 ArrayTaskThrottle=5
sleep 2
squeue -u jaeohshin -o "%.12i %.10j %.4t %.8M %.10R %.20E"

