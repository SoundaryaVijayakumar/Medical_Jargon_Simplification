#!/bin/bash

# MedExplain Project Startup Script
# This script starts all components of the Medical Jargon Simplification project

echo "========================================="
echo "Starting MedExplain Project"
echo "========================================="

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ ERROR: Docker daemon is not running!"
    echo "Please start Docker Desktop and try again."
    exit 1
fi

# Start Database
echo ""
echo "📦 Starting MySQL database..."
cd "$(dirname "$0")/database"
docker-compose up -d
if [ $? -eq 0 ]; then
    echo "✅ Database started successfully"
    echo "   Waiting for database to be ready..."
    sleep 10  # Wait for database to initialize
    # Test database connection
    for i in {1..30}; do
        if docker exec database-db-1 mysqladmin ping -h localhost --silent 2>/dev/null; then
            echo "✅ Database is ready!"
            break
        fi
        if [ $i -eq 30 ]; then
            echo "⚠️  Database may still be initializing..."
        fi
        sleep 1
    done
else
    echo "❌ Failed to start database"
    exit 1
fi

# Start Backend
echo ""
echo "🔧 Starting Backend server (FastAPI)..."
cd "$(dirname "$0")/backend"
source .venv/bin/activate
uvicorn main:medicalsearch --host 0.0.0.0 --port 8000 --reload > ../backend.log 2>&1 &
BACKEND_PID=$!
echo "✅ Backend server started (PID: $BACKEND_PID)"
echo "   Backend logs: backend.log"
sleep 3  # Wait for backend to initialize

# Start Frontend
echo ""
echo "🎨 Starting Frontend server (Flask)..."
cd "$(dirname "$0")"
cd frontend
source .venv/bin/activate
python3 main.py > ../frontend.log 2>&1 &
FRONTEND_PID=$!
echo "✅ Frontend server started (PID: $FRONTEND_PID)"
echo "   Frontend logs: frontend.log"
sleep 2

echo ""
echo "========================================="
echo "✅ All services started successfully!"
echo "========================================="
echo ""
echo "🌐 Access the application at:"
echo "   Frontend: http://localhost:5001"
echo "   Backend API: http://localhost:8000"
echo ""
echo "📝 To stop all services, run:"
echo "   ./stop_project.sh"
echo ""
echo "Process IDs:"
echo "   Backend: $BACKEND_PID"
echo "   Frontend: $FRONTEND_PID"
echo ""

# Save PIDs to file for stop script
echo "$BACKEND_PID" > ../.backend.pid
echo "$FRONTEND_PID" > ../.frontend.pid


