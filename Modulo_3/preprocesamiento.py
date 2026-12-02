import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from preparacion_datos import cargar_y_particionar

# ============================================================
# ORDEN CANÓNICO DE CATEGORÍAS
# ============================================================
# evaluacion.py (cold-start híbrido) asume que las primeras 5
# columnas de user_features e item_features son estas categorías
# en este orden. Forzamos ese orden aquí para garantizar alineación.
PREF_ORDER = ["Adventure", "Beaches", "City", "Historical", "Nature"]

# Sinónimos reales -> categoría canónica (edita si tu dataset usa otros nombres)
SINONIMOS = {
     "Beach": "Beaches",
    # "Historic": "Historical",
    # "Mountain": "Nature",
}


def _normalizar_categoria(valor):
    """Aplica strip y traduce sinónimos a la categoría canónica."""
    v = str(valor).strip()
    return SINONIMOS.get(v, v)


def preprocesar_features(datos):
    users = datos["users"]
    dest = datos["dest"]
    n_users = datos["n_users"]
    n_items = datos["n_items"]

    # 1. Diccionarios de interacciones por partición (garantiza cero fuga de datos)
    train_user_items = datos["train_df"].groupby('u_idx')['i_idx'].apply(set).to_dict()
    val_user_items = datos["val_df"].groupby('u_idx')['i_idx'].apply(set).to_dict()
    test_user_items = datos["test_df"].groupby('u_idx')['i_idx'].apply(set).to_dict()

    # 2. Features de Usuarios (Multi-Hot en Preferences + Gender + Adultos/Niños + EsFamilia)
    # CAMBIO: orden canónico forzado para que las 5 primeras columnas coincidan con
    # las que asume evaluacion.py en el cold-start híbrido.
    pref_mat = np.zeros((n_users, len(PREF_ORDER)), dtype=np.float32)
    for idx, row in users.iterrows():
        prefs_u = {_normalizar_categoria(p) for p in str(row['Preferences']).split(',')}
        for j, cat in enumerate(PREF_ORDER):
            if cat in prefs_u:
                pref_mat[idx, j] = 1.0

    gender_mat = OneHotEncoder(sparse_output=False).fit_transform(users[['Gender']])
    num_u_mat = StandardScaler().fit_transform(users[['NumberOfAdults', 'NumberOfChildren']])
    es_familia = (users['NumberOfChildren'] > 0).astype(np.float32).values.reshape(-1, 1)

    user_features = np.hstack([pref_mat, gender_mat, num_u_mat, es_familia]).astype(np.float32)

    # 3. Features de Destinos
    # CAMBIO: Type se codifica con el MISMO PREF_ORDER que las preferencias del usuario,
    # así user_features[:, :5] e item_features[:, :5] quedan alineadas 1:1.
    type_mat = np.zeros((n_items, len(PREF_ORDER)), dtype=np.float32)
    for idx, val in enumerate(dest['Type']):
        tipo = _normalizar_categoria(val)
        if tipo in PREF_ORDER:
            type_mat[idx, PREF_ORDER.index(tipo)] = 1.0

    # State y BestTimeToVisit: one-hot normal (no necesitan orden canónico)
    otros_cat = OneHotEncoder(sparse_output=False).fit_transform(dest[['State', 'BestTimeToVisit']])
    dest_num = StandardScaler().fit_transform(dest[['Popularity']])

    item_features = np.hstack([type_mat, otros_cat, dest_num]).astype(np.float32)

    # 4. Validación: falla pronto si faltan categorías canónicas
    tipos_reales = set(dest['Type'].dropna().astype(str).map(_normalizar_categoria).unique())
    faltantes = [c for c in PREF_ORDER if c not in tipos_reales]
    if faltantes:
        raise ValueError(
            f"\n[preprocesamiento] Categorías canónicas NO encontradas en dest['Type']: {faltantes}\n"
            f"Categorías reales: {sorted(tipos_reales)}\n"
            f"Canónicas esperadas: {PREF_ORDER}\n\n"
            "Ajusta PREF_ORDER o añade sinónimos en SINONIMOS al inicio de preprocesamiento.py."
        )

    print("\n=== PREPROCESAMIENTO DE ATRIBUTOS DE CONTENIDO ===")
    print(f"Matriz de atributos de usuario: {user_features.shape} (pref_order: {PREF_ORDER})")
    print(f"Matriz de atributos de destino: {item_features.shape} (type_order: {PREF_ORDER})")
    print(f"Categorías reales en dest['Type']: {sorted(tipos_reales)}")

    return {
        "user_features": user_features,
        "item_features": item_features,
        "train_user_items": train_user_items,
        "val_user_items": val_user_items,
        "test_user_items": test_user_items,
        "pref_order": PREF_ORDER,
        "type_order": PREF_ORDER,
    }


if __name__ == "__main__":
    datos = cargar_y_particionar()
    preprocesar_features(datos)