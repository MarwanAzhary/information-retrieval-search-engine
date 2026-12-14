@echo off
set JAVA_HOME=C:\Java8
set PATH=C:\Java8\bin;C:\hadoop\bin;%PATH%
set PYSPARK_PYTHON=C:\Py312\python.exe
set PYSPARK_DRIVER_PYTHON=C:\Py312\python.exe
set SPARK_LOCAL_IP=127.0.0.1
set TEMP=C:\Temp
set TMP=C:\Temp
set SPARK_LOCAL_DIRS=C:\Temp\spark
set HADOOP_HOME=C:\hadoop
C:\Py312\python.exe src\index_spark.py
C:\Py312\python.exe src\main.py
C:\Py312\python.exe src\check.py
pause
