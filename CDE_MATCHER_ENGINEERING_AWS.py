"""
CDE MATCHER ENGINE - AWS Optimized Version
Uses: Bedrock (embeddings), S3 (storage), DynamoDB (cache), OpenSearch (vector search)
"""

import boto3
import pandas as pd
import numpy as np
import json
import hashlib
import pickle
import os
from typing import List, Dict
from datetime import datetime

class CDEMatcherAWS:
    
    def __init__(self, 
                 s3_bucket: str,
                 dynamodb_table: str = "cde-embeddings-cache",
                 opensearch_endpoint: str = None,
                 region: str = "us-east-1",
                 cache_dir: str = "data/.embeddings_cache"):
        
        self.s3 = boto3.client('s3', region_name=region)
        self.bedrock = boto3.client('bedrock-runtime', region_name=region)
        self.dynamodb = boto3.resource('dynamodb', region_name=region)
        self.s3_bucket = s3_bucket
        self.cache_table = self.dynamodb.Table(dynamodb_table)
        self.opensearch_endpoint = opensearch_endpoint
        self._cache_dir = cache_dir
        os.makedirs(self._cache_dir, exist_ok=True)
        
    def _get_embedding_bedrock(self, texts: List[str], model_id: str = "cohere.embed-multilingual-v3") -> np.ndarray:
        """Generando embeddings usando Cohere Multilingual (mejor para español)"""
        embeddings = []
        
        for i, text in enumerate(texts):
            if i % 10 == 0:
                print(f"Procesando embedding {i+1}/{len(texts)}...")
            
            body = json.dumps({
                "texts": [text],
                "input_type": "search_document",
                "truncate": "END"
            })
            
            response = self.bedrock.invoke_model(
                modelId=model_id,
                body=body,
                contentType="application/json",
                accept="application/json"
            )
            
            result = json.loads(response['body'].read())
            embeddings.append(result['embeddings'][0])
        
        embeddings_array = np.array(embeddings)
        # Normalizar embeddings
        norms = np.linalg.norm(embeddings_array, axis=1, keepdims=True)
        return embeddings_array / norms
    
    def _hash_data(self, data: List[str]) -> str:
        """Generate hash for cache key"""
        data_str = "|".join(data)
        return hashlib.md5(data_str.encode()).hexdigest()[:8]
    
    def _get_cache_key(self, data_hash: str, tipo: str) -> str:
        """Clave de cache basada en hash de datos y tipo"""
        return os.path.join(self._cache_dir, f"{tipo}_{data_hash}.pkl")
    
    def _get_cached_embeddings(self, cache_key: str) -> np.ndarray:
        """Retrieve embeddings from cache"""
        if os.path.exists(cache_key):
            with open(cache_key, 'rb') as f:
                print(f"  Cargando desde cache: {cache_key}")
                return pickle.load(f)
        return None
    
    def _save_cached_embeddings(self, cache_key: str, embeddings: np.ndarray):
        """Save embeddings to cache"""
        with open(cache_key, 'wb') as f:
            pickle.dump(embeddings, f)
        print(f"  Cache guardado: {cache_key}")
    
    def cargar_datos_s3(self, campos_key: str, cdes_key: str):
        """Load data from S3"""
        import re
        
        campos_obj = self.s3.get_object(Bucket=self.s3_bucket, Key=campos_key)
        cdes_obj = self.s3.get_object(Bucket=self.s3_bucket, Key=cdes_key)
        
        self._campos_df = pd.read_csv(campos_obj['Body'], encoding='utf-8')
        self._cdes_df = pd.read_csv(cdes_obj['Body'], encoding='utf-8')
        
        # Limpiar espacios en blanco de todas las columnas string
        for col in self._campos_df.select_dtypes(include=['object']).columns:
            self._campos_df[col] = self._campos_df[col].fillna('').str.strip().str.replace(r'\s+', ' ', regex=True)
        
        for col in self._cdes_df.select_dtypes(include=['object']).columns:
            self._cdes_df[col] = self._cdes_df[col].fillna('').str.strip().str.replace(r'\s+', ' ', regex=True)
        
        self._cdes_df = self._cdes_df[self._cdes_df['es_cde'] == 'SI'].reset_index(drop=True)
        
        def limpiar_texto(texto: str) -> str:
            # No eliminar puntuación, solo normalizar espacios
            texto = re.sub(r'\s+', ' ', str(texto))
            return texto.strip()
        
        self._campos_df['campo_expandido'] = self._campos_df.apply(
            lambda row: limpiar_texto(f"{row['campo']} - {row['tabla']} - {row['schema']} - {row.get('dominio', '')} - {row.get('descripcion', '')}"),
            axis=1
        )
        
        self._cdes_df['texto_embedding'] = self._cdes_df.apply(
            lambda row: limpiar_texto(f"{row['data_element_name']} - {row.get('synonyms', '')} - {row.get('data_element_es', '')} - {row.get('descripcion', '')} - {row['subject_area']} {row['clase']}"),
            axis=1
        )
        
        print(f"Loaded: {len(self._campos_df)} campos, {len(self._cdes_df)} CDEs")
    
    def generar_embeddings(self):
        """Generate embeddings with local file caching"""
        hash_campos = self._hash_data(self._campos_df['campo_expandido'].tolist())
        hash_cdes = self._hash_data(self._cdes_df['texto_embedding'].tolist())
        
        cache_campos = self._get_cache_key(hash_campos, "campos")
        cache_cdes = self._get_cache_key(hash_cdes, "cdes")
        
        print("Generating campo embeddings...")
        self._embeddings_campos = self._get_cached_embeddings(cache_campos)
        if self._embeddings_campos is None:
            self._embeddings_campos = self._get_embedding_bedrock(
                self._campos_df['campo_expandido'].tolist()
            )
            self._save_cached_embeddings(cache_campos, self._embeddings_campos)
        
        print("Generating CDE embeddings...")
        self._embeddings_cdes = self._get_cached_embeddings(cache_cdes)
        if self._embeddings_cdes is None:
            self._embeddings_cdes = self._get_embedding_bedrock(
                self._cdes_df['texto_embedding'].tolist()
            )
            self._save_cached_embeddings(cache_cdes, self._embeddings_cdes)
        
        print(f"Embeddings ready: campos={self._embeddings_campos.shape}, cdes={self._embeddings_cdes.shape}")
    
    def match_cde_a_campos(self, threshold_auto=0.75, top_n=5) -> pd.DataFrame:
        """Match CDEs to physical fields using cosine similarity"""
        from sklearn.metrics.pairwise import cosine_similarity
        
        matriz = cosine_similarity(self._embeddings_cdes, self._embeddings_campos)
        resultados = []
        
        for i, cde_row in self._cdes_df.iterrows():
            scores = matriz[i]
            sorted_idx = np.argsort(scores)[::-1][:top_n]
            
            for rank, campo_idx in enumerate(sorted_idx, 1):
                score = float(scores[campo_idx])
                campo_row = self._campos_df.iloc[campo_idx]
                
                status = "AUTO_MATCH" if rank == 1 and score >= threshold_auto else "REVIEW"
                
                resultados.append({
                    "cde_id": cde_row['data_element_id'],
                    "cde_name": cde_row['data_element_name'],
                    "rank": rank,
                    "campo_fisico": campo_row['campo'],
                    "tabla": campo_row['tabla'],
                    "schema": campo_row['schema'],
                    "score": round(score, 4),
                    "status": status,
                })
        
        return pd.DataFrame(resultados)
    
    def buscar_por_concepto(self, query: str, top_n: int = 10) -> pd.DataFrame:
        """Búsqueda semántica: usuario de negocio busca un concepto en lenguaje natural
        
        Ejemplo:
            query = "saldo del cliente"
            query = "fecha de cierre de cuenta"
            query = "número de contrato"
        """
        from sklearn.metrics.pairwise import cosine_similarity
        
        # Generar embedding de la búsqueda
        query_embedding = self._get_embedding_bedrock([query])
        
        # Buscar en campos físicos
        scores = cosine_similarity(query_embedding, self._embeddings_campos)[0]
        sorted_idx = np.argsort(scores)[::-1][:top_n]
        
        resultados = []
        for rank, idx in enumerate(sorted_idx, 1):
            campo_row = self._campos_df.iloc[idx]
            score = float(scores[idx])
            
            resultados.append({
                "rank": rank,
                "campo_fisico": campo_row['campo'],
                "tabla": campo_row['tabla'],
                "schema": campo_row['schema'],
                "score": round(score, 4),
                "relevancia": "Alta" if score >= 0.7 else "Media" if score >= 0.5 else "Baja"
            })
        
        return pd.DataFrame(resultados)
    
    def guardar_resultados_s3(self, resultados: pd.DataFrame, output_key: str):
        """Save results to S3"""
        csv_buffer = resultados.to_csv(index=False)
        self.s3.put_object(
            Bucket=self.s3_bucket,
            Key=output_key,
            Body=csv_buffer,
            ContentType='text/csv'
        )
        print(f"Results saved to s3://{self.s3_bucket}/{output_key}")


if __name__ == "__main__":
    matcher = CDEMatcherAWS(
        s3_bucket="x-analytics-dataingested",  # Sin s3:// ni rutas
        dynamodb_table="cde-embeddings-cache"
    )
    
    matcher.cargar_datos_s3("data_test/campos_fisicos.csv", "data_test/enterprise_data_mode_descripciones.csv")
    matcher.generar_embeddings()
    resultados = matcher.match_cde_a_campos()
    matcher.guardar_resultados_s3(resultados, "results/matching_results.csv")
