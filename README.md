# System Rekomendacji Muzyki (Music Recommendation System)

## Opis projektu

Aplikacja webowa służąca do analizy, implementacji i oceny algorytmów rekomendacji muzyki opartych na uczeniu maszynowym.

Projekt implementuje i porównuje trzy podejścia:

- **Filtrowanie oparte na treści (Content-Based Filtering - CBF)**
- **Filtrowanie kolaboratywne (Collaborative Filtering - CF)** 
- **Podejście hybrydowe**

Aplikacja zbiera preferencje muzyczne użytkowników, generuje spersonalizowane rekomendacje i pozwala na ocenę satysfakcji z działania każdego z algorytmów. Utwory są odtwarzane bezpośrednio w przeglądarce przy pomocy publicznych, osadzonych odtwarzaczy Spotify (iframe).

---

## Wymagania systemowe

- **Język programowania:** Python 3.10.x  
- **Framework webowy:** Flask  
- **Baza danych:** SQLite  
- **Wymagane biblioteki:** znajdują się w pliku `requirements.txt`

---

## Struktura projektu

### instance/
- `music.db` - gotowa baza danych SQLite

### scripts/
- `als.py` - implementacja ALS do Collaborative Filtering  
- `als_grid_search_results.csv` - wyniki strojenia hiperparametrów  
- `generate_plots.py` - generowanie wykresów z eksperymentów  
- `generate_users.py` - generator sztucznych użytkowników  

### static/
- `style.css` - style CSS

### templates/
- `index.html` - strona główna  
- `login.html` - logowanie  
- `recommendations.html` - rekomendacje  
- `register.html` - rejestracja  

### Pliki główne
- `app.py` - główny plik inicjalizujący aplikację i serwer 
- `models.py` - definicje modeli bazy danych (User, Track, Rating, Metrics)
- `recommendations.py` - implementacja algorytmów CBF, CF oraz hybrydowego  
- `routes.py` - definicje tras (endpointów) obsługujących logikę 
- `requirements.txt` - plik z wymaganymi bibliotekami i ich wersjami

---

## Instrukcja instalacji i uruchomienia

Instrukcja zakłada, że na komputerze jest zainstalowany Python w wersji 3.10.x oraz że interpreter Python został dodany do zmiennej środowiskowej PATH, dzięki czemu polecenia python oraz pip są dostępne z poziomu PowerShell.

### 1. Przygotowanie plików

Należy wypakować archiwum `WMP-123687-LIC-kod.zip` do wybranego katalogu.

### 2. Przejście do katalogu projektu

Należy uruchomić PowerShell i przejść do katalogu projektu:

```powershell
cd "ścieżka_do_wypakowanego_projektu"
```

### 3. Instalacja zależności

Należy zainstalować wymagane biblioteki:

```powershell
pip install -r requirements.txt
```

### 4. Uruchomienie aplikacji

Aplikację należy uruchomić poleceniem:

```powershell
python app.py
```

### 5. Dostęp do aplikacji

Po uruchomieniu serwera Flask aplikacja będzie dostępna pod adresem:

```
http://127.0.0.1:5000/
```


## Instrukcja użytkowania

Po uruchomieniu aplikacji i przejściu na stronę startową:

- Należy założyć konto użytkownika, podając login, hasło oraz wybierając od 1 do maksymalnie 4 ulubionych gatunków muzycznych z listy 13 dostępnych.
- System losuje 50 utworów (30 z preferowanych gatunków, 20 z pozostałych).
- Każdy utwór należy odsłuchać i ocenić w skali 1-5 gwiazdek, a następnie zatwierdzić przyciskiem *Submit*.

Proces oceniania jest podzielony na cztery etapy:  
po 5, 15, 30 i 50 utworach system informuje o osiągnięciu kolejnych „*kamieni milowych*”.

Po każdym etapie można wygenerować rekomendacje przyciskiem *Get Recommendations*.  
System zwraca po 10 rekomendacji dla każdego modelu: CF, CBF, Hybrid.

Użytkownik ocenia rekomendowane utwory pod względem satysfakcji z działania algorytmu (1-5).  
Wypełnienie ankiety jest wymagane, aby kontynuować proces oceniania.

---

## Dodatkowe informacje

Pliki:

- `als.py`
- `als_grid_search_results.csv`
- `generate_plots.py`
- `generate_users.py`

są dołączone jedynie poglądowo - nie są wymagane do uruchomienia aplikacji.

Baza danych `music.db` jest dostarczona wraz z projektem i nie wymaga dodatkowej inicjalizacji ani migracji.
