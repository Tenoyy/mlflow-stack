# mlflow-stack

Инструкция по первому запуску.
- Скопировать папку в любое удобное место
- Запустить docker-compose up --build через Windows PowerShell (PowerShell должен быть запущен от имени администратора)
 <img width="497" height="32" alt="image" src="https://github.com/user-attachments/assets/e312fc2e-c964-409e-8e2f-93e486ac115c" />

Docker Desktop после запуска:
<img width="1611" height="249" alt="image" src="https://github.com/user-attachments/assets/133b78e5-f1fb-4cb2-aa1d-0cde885a0369" />
В процессе развёртывания происходит сборка двух контейнеров - mlflow-server и fastapi-app
При первом запуске в mlflow-server нет необходимой модели, требуется разместить её туда. Для этого существует скрипт save_model. Он запускается всего один раз для копирования модели с HuggingFace и записывает её в mlflow-server.
После размещения модели все контейнеры должны быть запущены.

Swagger находится по адресу 127.0.0.1:8000/docs
MlFlow-server находится по адресу 127.0.0.1:5000, MinIO доступен по 127.0.0.1:9000

MinIO Console (127.0.0.1:9000)
<img width="1567" height="834" alt="image" src="https://github.com/user-attachments/assets/917d0d0d-2e69-48e7-8dcc-7be6c4c10e32" />

Логин и пароль: minioadmin
<img width="1877" height="491" alt="image" src="https://github.com/user-attachments/assets/c7feac23-af68-405e-b576-ae7a28714b55" />

Внешний вид Swagger'а после перехода на 127.0.0.1:8000
<img width="1542" height="868" alt="image" src="https://github.com/user-attachments/assets/c573e0f9-91fb-4d36-8846-8dd6bb39a8a3" />

Проверка работы /predict
<img width="1164" height="890" alt="image" src="https://github.com/user-attachments/assets/b9193eed-2a21-484e-a047-3ae74c4b273f" />

Проверка работы /predict_batch
<img width="1084" height="921" alt="image" src="https://github.com/user-attachments/assets/8961cae9-805e-446c-a499-b00b75fcc4be" />

Переход на 127.0.0.1:5000 (MlFlow)
<img width="1699" height="775" alt="image" src="https://github.com/user-attachments/assets/59f1a2ba-6ff4-4383-82e1-10d83e00e2c7" />
