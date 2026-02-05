#!/bin/bash
# MPCE-Net 간단 진행상황 모니터링

echo "🔄 MPCE-Net 하이퍼파라미터 최적화 현황 $(date '+%H:%M:%S')"
echo "="*60

# 실행 중인 프로세스 수
running_processes=$(pgrep -f "main.py" | wc -l)
echo "📊 실행 중인 실험: $running_processes개"

# GPU 사용률
echo "🖥️ GPU 사용률:"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | 
while IFS=',' read gpu_id util mem_used mem_total; do
    mem_usage=$(echo "scale=1; $mem_used * 100 / $mem_total" | bc 2>/dev/null || echo "?")
    echo "   GPU $gpu_id: ${util}% 연산, ${mem_usage}% 메모리"
done

# 완료된 실험 수
completed=$(find outputs -name "results.json" 2>/dev/null | wc -l)
failed_logs=$(ls *.log 2>/dev/null | xargs grep -l "failed\|error" | wc -l)
echo "✅ 완료: ${completed}개, ❌ 실패: ${failed_logs}개"

# 최근 로그 상태
echo "📝 최근 활동:"
if ls *.log >/dev/null 2>&1; then
    latest_log=$(ls -t *.log | head -1)
    echo "   최신 로그: $latest_log"
    last_line=$(tail -1 "$latest_log" 2>/dev/null | cut -c1-80)
    echo "   → $last_line..."
fi

# MLflow 서버 상태
echo "📡 MLflow 상태:"
if timeout 3 curl -s http://163.152.219.200:5000/ >/dev/null 2>&1; then
    echo "   ✅ MLflow 서버 정상 연결"
else
    echo "   ❌ MLflow 서버 연결 실패"
fi

# 디스크 공간
disk_usage=$(df -h . | tail -1 | awk '{print $3 "/" $2 " (" $5 ")"}')
echo "💾 디스크 사용량: $disk_usage"

# 시스템 부하
load_avg=$(uptime | awk -F'load average:' '{print $2}' | awk '{print $1}' | sed 's/,//')
echo "⚡ 시스템 부하: $load_avg"

echo ""
echo "🔄 실시간 모니터링: watch -n 30 ./quick_monitor.sh"
echo "📊 MLflow UI: http://163.152.219.200:5000/"
echo "🛑 중단: pkill -f main.py"
