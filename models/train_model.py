import os
import random
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

# Define directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ---------------------------------------------------------
# 1. Dataset Generation
# ---------------------------------------------------------
def generate_synthetic_data(num_samples=2000):
    print(f"Generating {num_samples} synthetic bug reports...")
    
    # Vocabulary components
    modules = {
        'Auth': ['login process', 'JWT authorization', 'auth verification token', 'session credentials validation', 'signup form registration', 'password reset page'],
        'Database': ['database query connection', 'SQL transactional operation', 'postgres connection pool', 'SQLite query executor', 'cache manager storage', 'backup scheduler sync'],
        'API': ['API gateway endpoint', 'REST router controller', 'payment transaction endpoint', 'JSON parser payload', 'GET request processing', 'POST upload handler'],
        'Frontend': ['navbar responsive rendering', 'dashboard layout alignment', 'CSS style parser', 'main dashboard view', 'React component rendering', 'footer link grid'],
        'UI': ['button click event handler', 'color theme toggle switches', 'typography styling layout', 'input text box field', 'icon graphic assets', 'modal dialog window'],
        'Core': ['memory allocator leak', 'CPU thread utilization pool', 'garbage collector routine', 'main engine configuration', 'background task scheduler', 'system IO handler'],
        'Backend': ['file export module converter', 'search indexing parser', 'email notification template', 'report export compiler', 'async task queue daemon', 'CSV file processor']
    }
    
    bug_actions = ['crashes unexpectedly', 'fails to load data', 'times out with code 504', 'throws NullPointerException', 'returns 500 Internal Server Error', 'freezes on interaction', 'leaks socket memory', 'gets stuck in an infinite loop', 'corrupts user records', 'denies valid access credentials', 'becomes completely unresponsive', 'breaks design template grid']
    bug_issues = ['due to a NullPointer error', 'with a ConnectionRefused message', 'throwing a ParseException', 'leaving a blank screen', 'with overlapping page elements', 'causing negative math calculations', 'omitting mandatory validation parameters', 'generating an unhandled promise rejection', 'resulting in memory usage spikes', 'reporting status code 502']
    
    feature_actions = ['add support for', 'implement localization for', 'integrate OAuth authentication for', 'request PDF export for', 'create automated backups for', 'support custom workspace configuration for', 'enable real-time notifications for', 'provide responsive dashboard styling for', 'refactor and clean up code in', 'optimize query performance of']
    feature_benefits = ['to improve developer experience', 'to support internationalization', 'to enhance platform security', 'for better auditing and reports', 'to prevent catastrophic data loss', 'to improve mobile usability', 'to satisfy enterprise customer demands', 'to remove legacy code technical debt', 'to speed up response times', 'to modernise user experience design']

    reproduction_steps = [
        "Steps to reproduce:\n1. Open the application.\n2. Navigate to the relevant tab.\n3. Execute the standard trigger action.\n4. Observe the unexpected output or halt state.",
        "To reproduce this behavior:\n1. Click the primary button.\n2. Fill out all input parameters.\n3. Click save.\n4. The process halts without notification.",
        "Reproduction path:\n1. Access the API gateway.\n2. Send a POST request with invalid payload.\n3. Observe that the server does not handle the error gracefully.\n4. The application returns an internal server crash report."
    ]

    data = []
    
    for i in range(num_samples):
        # 55% chance it is a real bug, 45% chance it's a feature request, task, or question (Noise)
        is_bug = 1 if random.random() < 0.55 else 0
        
        # Select component
        component = random.choice(list(modules.keys()))
        module_term = random.choice(modules[component])
        
        # Priority and severity mapping
        priority_levels = ['P1', 'P2', 'P3', 'P4']
        severity_levels = ['Low', 'Medium', 'High', 'Critical']
        
        reporter_exp = random.choice(['Novice', 'Intermediate', 'Expert'])
        
        if is_bug == 1:
            # Bug titles & descriptions
            action = random.choice(bug_actions)
            issue = random.choice(bug_issues)
            
            title = f"{module_term.capitalize()} {action}"
            
            # Severity / Priority correlation
            if any(term in action or term in issue for term in ['crashes', 'NullPointer', 'Server Error', 'corrupts', 'infinite loop', 'memory']):
                severity = random.choice(['High', 'Critical'])
                priority = random.choice(['P1', 'P2'])
            elif any(term in action or term in issue for term in ['fails', 'times out', 'denies', '502', 'ConnectionRefused']):
                severity = random.choice(['Medium', 'High'])
                priority = random.choice(['P2', 'P3'])
            else:
                severity = random.choice(['Low', 'Medium'])
                priority = random.choice(['P3', 'P4'])
                
            steps = random.choice(reproduction_steps)
            description = (
                f"Description: The system encountered an error while processing the {module_term}. "
                f"We observed that the system {action} {issue}.\n\n"
                f"{steps}\n\n"
                f"Environment: Production, OS: Windows, Browser: Chrome.\n"
                f"Additional logs suggest a stack trace failure occurred during the lifecycle call."
            )
            
            # Numeric columns
            comments = int(np.random.poisson(lam=7 if severity in ['High', 'Critical'] else 4))
            attachments = int(random.choices([0, 1, 2, 3], weights=[0.2, 0.4, 0.3, 0.1])[0])
            
        else:
            # Feature request / tasks titles & descriptions
            act = random.choice(feature_actions)
            benefit = random.choice(feature_benefits)
            
            title = f"{act.capitalize()} {module_term}"
            
            # Feature requests are lower severity and priority
            severity = random.choice(['Low', 'Medium'])
            priority = random.choice(['P3', 'P4'])
            
            description = (
                f"Feature Request: I would like to propose an enhancement to {act} the {module_term}. "
                f"This enhancement will be highly beneficial {benefit}.\n\n"
                f"Proposed Implementation details:\n"
                f"- Modify the UI/API components to support the new structure.\n"
                f"- Add unit test coverage and extend the docs.\n"
                f"- Verify performance does not regress."
            )
            
            # Numeric columns
            comments = int(np.random.poisson(lam=2))
            attachments = int(random.choices([0, 1], weights=[0.8, 0.2])[0])
            
        # Add some random noise to comments/attachments to avoid zero values
        comments = max(0, comments)
        attachments = max(0, attachments)
        
        data.append({
            'title': title,
            'description': description,
            'component': component,
            'severity': severity,
            'priority': priority,
            'reporter_experience': reporter_exp,
            'comments_count': comments,
            'attachments_count': attachments,
            'is_bug': is_bug
        })
        
    df = pd.DataFrame(data)
    csv_path = os.path.join(DATA_DIR, 'bug_dataset.csv')
    df.to_csv(csv_path, index=False)
    print(f"Dataset saved to {csv_path} with shape {df.shape}")
    return df

# ---------------------------------------------------------
# 2. Model Training
# ---------------------------------------------------------
def train_models(df):
    print("Pre-processing text and preparing model training...")
    
    # Combine title and description as text feature
    df['text_content'] = df['title'] + " " + df['description']
    
    # Train-test split
    X_train, X_test, y_train_bug, y_test_bug = train_test_split(
        df['text_content'], df['is_bug'], test_size=0.2, random_state=42
    )
    
    # ---------------------------------------------------------
    # Model 1: Bug Detector (Random Forest)
    # ---------------------------------------------------------
    print("\n--- Training Bug Classifier ---")
    bug_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=1000, stop_words='english', ngram_range=(1, 2))),
        ('clf', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ])
    bug_pipeline.fit(X_train, y_train_bug)
    y_pred_bug = bug_pipeline.predict(X_test)
    bug_acc = accuracy_score(y_test_bug, y_pred_bug)
    print(f"Bug Classifier Accuracy: {bug_acc * 100:.2f}%")
    print(classification_report(y_test_bug, y_pred_bug, target_names=['Not Bug', 'Bug']))
    
    # Save model
    bug_model_path = os.path.join(MODELS_DIR, 'bug_classifier.pkl')
    joblib.dump(bug_pipeline, bug_model_path)
    print(f"Saved bug classifier to {bug_model_path}")
    
    # ---------------------------------------------------------
    # Model 2: Severity Predictor (Gradient Boosting)
    # ---------------------------------------------------------
    print("\n--- Training Severity Predictor ---")
    # Train on full text, label is severity
    X_train_sev, X_test_sev, y_train_sev, y_test_sev = train_test_split(
        df['text_content'], df['severity'], test_size=0.2, random_state=42
    )
    
    severity_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=1000, stop_words='english', ngram_range=(1, 2))),
        ('clf', GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42))
    ])
    severity_pipeline.fit(X_train_sev, y_train_sev)
    y_pred_sev = severity_pipeline.predict(X_test_sev)
    sev_acc = accuracy_score(y_test_sev, y_pred_sev)
    print(f"Severity Predictor Accuracy: {sev_acc * 100:.2f}%")
    print(classification_report(y_test_sev, y_pred_sev))
    
    # Save model
    severity_model_path = os.path.join(MODELS_DIR, 'severity_classifier.pkl')
    joblib.dump(severity_pipeline, severity_model_path)
    print(f"Saved severity classifier to {severity_model_path}")
    
    # ---------------------------------------------------------
    # Model 3: Component Predictor (Logistic Regression)
    # ---------------------------------------------------------
    print("\n--- Training Component Predictor ---")
    X_train_comp, X_test_comp, y_train_comp, y_test_comp = train_test_split(
        df['text_content'], df['component'], test_size=0.2, random_state=42
    )
    
    component_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=1000, stop_words='english', ngram_range=(1, 2))),
        ('clf', LogisticRegression(max_iter=500, solver='lbfgs', random_state=42))
    ])
    component_pipeline.fit(X_train_comp, y_train_comp)
    y_pred_comp = component_pipeline.predict(X_test_comp)
    comp_acc = accuracy_score(y_test_comp, y_pred_comp)
    print(f"Component Predictor Accuracy: {comp_acc * 100:.2f}%")
    print(classification_report(y_test_comp, y_pred_comp))
    
    # Save model
    component_model_path = os.path.join(MODELS_DIR, 'component_classifier.pkl')
    joblib.dump(component_pipeline, component_model_path)
    print(f"Saved component classifier to {component_model_path}")
    
    print("\nAll models trained and saved successfully!")

if __name__ == "__main__":
    df = generate_synthetic_data()
    train_models(df)
