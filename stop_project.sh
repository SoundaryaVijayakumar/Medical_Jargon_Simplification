#!/bin/bash

# MedExplain Project Stop Script

echo "Stopping MedExplain Project services..."

# Stop backend
if [ -f .backend.pid ]; then
    BACKEND_PID=$(cat .backend.pid)
    if ps -p $BACKEND_PID > /dev/null 2>&1; then
        kill $BACKEND_PID
        echo "✅ Stopped backend server (PID: $BACKEND_PID)"
    fi
    rm .backend.pid
fi

# Stop frontend
if [ -f .frontend.pid ]; then
    FRONTEND_PID=$(cat .frontend.pid)
    if ps -p $FRONTEND_PID > /dev/null 2>&1; then
        kill $FRONTEND_PID
        echo "✅ Stopped frontend server (PID: $FRONTEND_PID)"
    fi
    rm .frontend.pid
fi

# Stop database
cd "$(dirname "$0")/database"
docker-compose down
echo "✅ Stopped database"

echo ""
echo "All services stopped."





