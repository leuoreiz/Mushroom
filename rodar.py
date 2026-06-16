import subprocess

print("Executando Etapa 1 (montagem e limpeza do dataset)...")
subprocess.run(["python", "1_montar_dataset.py"])

print("\nExecutando Etapa 2 (treinamento e avaliacao)...")
subprocess.run(["python", "2_treinar_modelo.py"])

print("\nExecutando Etapa 3 (inferencia)...")
subprocess.run(["python", "3_inferencia.py"])
