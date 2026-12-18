# Launch the AI-Based Route Optimization Streamlit Dashboard
$py = "C:\Users\patel\AppData\Roaming\uv\python\cpython-3.15.3-windows-x86_64-none\python.exe"
$env:PYTHONPATH = "$PSScriptRoot\.pydeps;$PSScriptRoot"
& $py -m streamlit run "$PSScriptRoot\app\dashboard.py" --server.port 8501
