import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sentence_transformers import SentenceTransformer
import joblib
import re
import time
import io
import demoji
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from spellchecker import SpellChecker
import nltk
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import contractions

# Download NLTK resources if not already
nltk.download('wordnet')
nltk.download('stopwords')

# Page configuration
st.set_page_config(
    page_title="WLB Sentiment Analysis",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        color: white;
        box-shadow: 0 10px 25px rgba(0,0,0,0.1);
    }
    .result-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 2rem;
        border-radius: 1rem;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 10px 25px rgba(0,0,0,0.1);
    }
    .recommendation-card {
        background: white;
        color: #333333;
        padding: 1.5rem;
        border-radius: 1rem;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .stButton>button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 2rem;
        padding: 0.75rem 2rem;
        font-weight: bold;
        border: none;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
        transform: translateY(-2px);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'predictions' not in st.session_state:
    st.session_state.predictions = None
if 'bulk_results' not in st.session_state:
    st.session_state.bulk_results = None
if 'recommendation_analysis' not in st.session_state:
    st.session_state.recommendation_analysis = None

# ==================== RECOMMENDATION ENGINE ====================
class WLBRecommendationEngine:
    """HR Recommendation Engine for Work-Life Balance Issues"""
    
    def __init__(self):
        self.recommendation_matrix = {

            # === WORKLOAD ===
            ('workload', 'negative'): {
                'priority': 'HIGH',
                'actions': [
                    'Conduct immediate workload assessment and redistribution analysis through open communication',
                    'Review staffing levels and consider hiring additional resources',
                    'Implement workload tracking system to identify bottlenecks',
                    'Provide time management and prioritization training',
                    'Review project scoping and deadline-setting processes',
                    'Consider temporary contractors for peak periods',
                    'Establish clear guidelines for reasonable workload expectations'
                ]
            },
            
            # === WORKING HOURS ===
            ('working hours', 'negative'): {
                'priority': 'HIGH',
                'actions': [
                    'Enforce strict adherence to contracted working hours',
                    'Implement overtime tracking and approval system',
                    'Review and revise overtime compensation policies',
                    'Establish "no meeting" hours and core working hours policy',
                    'Introduce flexible working hours options',
                    'Monitor and address after-hours email culture',
                    'Provide manager training on respecting working hour boundaries'
                ]
            },
            
            # === FLEXIBLE WORK ARRANGEMENT ===
            ('flexible working arrangement', 'negative'): {
                'priority': 'HIGH',
                'actions': [
                    'Develop or revise flexible working policy immediately',
                    'Implement remote work options (hybrid/full remote)',
                    'Establish clear approval criteria for flexible arrangements',
                    'Provide technology infrastructure for remote work',
                    'Train managers on managing remote/hybrid teams effectively',
                    'Create flexible hours policy (e.g., core hours system)',
                    'Address stigma around using flexible work options',
                    'Establish metrics-based performance evaluation (not presence-based)'
                ]
            },
            
            # === ORGANIZATIONAL CULTURE ===
            ('organizational culture', 'negative'): {
                'priority': 'HIGH',
                'actions': [
                    'Conduct leadership accountability review',
                    'Implement mandatory leadership training on work-life balance',
                    'Establish explicit policies against after-hours communication expectations',
                    'Create anonymous reporting system for cultural violations',
                    'Implement "right to disconnect" policy',
                    'Launch company-wide culture change initiative',
                    'Address toxic behaviors through disciplinary action if needed',
                    'Establish leadership role modeling requirements',
                ]
            },
            
            # === NEUTRAL CASES ===
            ('workload', 'neutral'): {
                'priority': 'MODERATE',
                'actions': [
                    'Monitor workload distribution regularly to prevent overload',
                    'Implement quarterly workload reviews with team members'
                ]
            },
            ('working hours', 'neutral'): {
                'priority': 'MODERATE',
                'actions': [
                    'Continue monitoring working hours to maintain balance',
                    'Conduct periodic check-ins on work-life balance'
                ]
            },
            ('flexible working arrangement', 'neutral'): {
                'priority': 'MODERATE',
                'actions': [
                    'Review and update flexible working policies regularly',
                    'Gather ongoing feedback on flexibility needs'
                ]
            },
            ('organizational culture', 'neutral'): {
                'priority': 'MODERATE',
                'actions': [
                    'Conduct regular culture pulse surveys',
                    'Maintain open communication channels with leadership'
                ]
            },
            
            # === POSITIVE CASES ===
            ('workload', 'positive'): {
                'priority': 'MAINTAIN',
                'actions': [
                    'Document and share successful workload management practices',
                    'Continue current approach with regular reviews'
                ]
            },
            ('working hours', 'positive'): {
                'priority': 'MAINTAIN',
                'actions': [
                    'Maintain current working hour policies',
                    'Share success stories to encourage other teams'
                ]
            },
            ('flexible working arrangement', 'positive'): {
                'priority': 'MAINTAIN',
                'actions': [
                    'Continue supporting flexible work arrangements',
                    'Showcase as best practice for other departments'
                ]
            },
            ('organizational culture', 'positive'): {
                'priority': 'MAINTAIN',
                'actions': [
                    'Maintain and reinforce positive cultural practices',
                    'Recognize and reward behaviors that support work-life balance'
                ]
            }
        }

    def get_single_feedback_recommendations(self, aspect, sentiment):
        recommendations = {
            # NEGATIVE - Critical actions needed (4 actions)
            ('Workload', 'Negative'): [
                " Conduct immediate workload assessment and redistribution",
                " Review staffing levels - consider hiring additional resources",
                " Implement workload tracking and monitoring system",
                " Provide time management and prioritization training"
            ],
            ('Working Hours', 'Negative'): [
                " Enforce strict working hour limits and boundaries",
                " Implement time-tracking systems to monitor overtime",
                " Reduce after-hours communication expectations",
                " Review and adjust unrealistic project deadlines"
            ],
            ('Flexible Working Arrangement', 'Negative'): [
                " Develop and implement comprehensive flexible working policy",
                " Invest in remote work infrastructure and tools",
                " Train managers on effectively managing flexible teams",
                " Remove stigma around flexible work arrangements"
            ],
            ('Organizational Culture', 'Negative'): [
                " Conduct immediate leadership accountability review",
                " Implement mandatory work-life balance training for all leaders",
                " Establish clear 'right to disconnect' policy",
                " Create anonymous cultural violation reporting system"
            ],
            
            # NEUTRAL - Preventive measures (2 actions)
            ('Workload', 'Neutral'): [
                " Monitor workload distribution regularly to prevent overload",
                " Implement quarterly workload reviews with team members"
            ],
            ('Working Hours', 'Neutral'): [
                " Continue monitoring working hours to maintain balance",
                " Conduct periodic check-ins on work-life balance"
            ],
            ('Flexible Working Arrangement', 'Neutral'): [
                " Review and update flexible working policies regularly",
                " Gather ongoing feedback on flexibility needs"
            ],
            ('Organizational Culture', 'Neutral'): [
                " Conduct regular culture pulse surveys",
                " Maintain open communication channels with leadership"
            ],
            
            # POSITIVE - Maintain and reinforce (2 actions)
            ('Workload', 'Positive'): [
                " Document and share successful workload management practices",
                " Continue current approach with regular reviews"
            ],
            ('Working Hours', 'Positive'): [
                " Maintain current working hour policies",
                " Share success stories to encourage other teams"
            ],
            ('Flexible Working Arrangement', 'Positive'): [
                " Continue supporting flexible work arrangements",
                " Showcase as best practice for other departments"
            ],
            ('Organizational Culture', 'Positive'): [
                " Maintain and reinforce positive cultural practices",
                " Recognize and reward behaviors that support work-life balance"
            ]
        }
        
        key = (aspect.strip(), sentiment.strip())
        return recommendations.get(key, [
            " Review this case manually for appropriate actions",
            " Consult with HR for specific recommendations"
        ])
    
    def get_recommendations(self, aspect, sentiment):
        key = (aspect.lower().strip(), sentiment.lower().strip())
        return self.recommendation_matrix.get(key, {
            'priority': 'UNKNOWN',
            'actions': ['Review case manually - aspect/sentiment combination not recognized']
        })
    
    def _calculate_health_score(self, df, sentiment_col):
        sentiment_weights = {'Positive': 1, 'Neutral': 0.5, 'Negative': 0}
        scores = df[sentiment_col].map(sentiment_weights)
        health_score = (scores.mean() * 100)
        
        if health_score >= 70:
            status = 'HEALTHY'
        elif health_score >= 50:
            status = 'MODERATE'
        elif health_score >= 30:
            status = 'AT RISK'
        else:
            status = 'CRITICAL'
        
        return {'score': round(health_score, 2), 'status': status}
    
    def analyze_dataset(self, df, aspect_col='Aspect', sentiment_col='Sentiment'):
        combinations = df.groupby([aspect_col, sentiment_col]).size().reset_index(name='count')
        combinations['percentage'] = (combinations['count'] / len(df) * 100).round(2)
        
        # Separate by sentiment
        negative_combos = combinations[combinations[sentiment_col] == 'Negative'].copy()
        neutral_combos = combinations[combinations[sentiment_col] == 'Neutral'].copy()
        positive_combos = combinations[combinations[sentiment_col] == 'Positive'].copy()
        
        recs = []
        
        # Priority logic:
        # 1. If there are negative reviews:
        #    - Highest count = CRITICAL
        #    - Second highest = HIGH
        # 2. If NO negative reviews but there are neutral:
        #    - Highest neutral count = CRITICAL
        #    - Second highest neutral = HIGH
        
        if len(negative_combos) > 0:
            # Sort negative by count
            negative_combos = negative_combos.sort_values('count', ascending=False)
            
            # Identify threshold counts
            top_count = negative_combos['count'].max()
            second_count = negative_combos['count'].nlargest(2).iloc[-1] if len(negative_combos) > 1 else None

            for _, row in negative_combos.iterrows():
                rec = self.get_recommendations(row[aspect_col], row[sentiment_col])

                # Assign priority dynamically
                if row['count'] == top_count:
                    priority = 'CRITICAL'
                elif second_count is not None and row['count'] == second_count:
                    priority = 'HIGH'
                else:
                    priority = 'MODERATE'
                            
                recs.append({
                    'aspect': row[aspect_col],
                    'sentiment': row[sentiment_col],
                    'count': row['count'],
                    'percentage': row['percentage'],
                    'priority': priority,
                    'actions': rec['actions']
                })
        
        elif len(neutral_combos) > 0:
            # No negative reviews, use neutral as priority
            neutral_combos = neutral_combos.sort_values('count', ascending=False)
            
             # Determine the top and second-highest neutral counts
            top_count = neutral_combos['count'].max()
            second_count = (
                neutral_combos['count'].nlargest(2).iloc[-1]
                if len(neutral_combos) > 1 else None
            )

            for _, row in neutral_combos.iterrows():
                rec = self.get_recommendations(row[aspect_col], row[sentiment_col])

                # Assign priority dynamically based on count value
                if row['count'] == top_count:
                    priority = 'CRITICAL'
                elif second_count is not None and row['count'] == second_count:
                    priority = 'HIGH'
                else:
                    priority = 'MODERATE'
                
                recs.append({
                    'aspect': row[aspect_col],
                    'sentiment': row[sentiment_col],
                    'count': row['count'],
                    'percentage': row['percentage'],
                    'priority': priority,
                    'actions': rec['actions']
                })
            
        
        else:
            # Only positive reviews (best case scenario!)
            for _, row in positive_combos.iterrows():
                rec = self.get_recommendations(row[aspect_col], row[sentiment_col])
                recs.append({
                    'aspect': row[aspect_col],
                    'sentiment': row[sentiment_col],
                    'count': row['count'],
                    'percentage': row['percentage'],
                    'priority': 'MAINTAIN',
                    'actions': rec['actions']
                })
        
        # Sort by priority
        priority_order = {'CRITICAL': 0, 'HIGH': 1, 'MODERATE': 2, 'MAINTAIN': 3}
        recs_df = pd.DataFrame(recs)
        recs_df['priority_rank'] = recs_df['priority'].map(priority_order)
        recs_df = recs_df.sort_values(['priority_rank', 'count'], ascending=[True, False])
        
        return {
            'summary': {
                'total_reviews': len(df),
                'negative_reviews': len(df[df[sentiment_col] == 'Negative']),
                'negative_percentage': round((len(df[df[sentiment_col] == 'Negative']) / len(df) * 100), 2),
                'overall_health': self._calculate_health_score(df, sentiment_col)
            },
            'combinations': combinations,
            'detailed_recommendations': recs_df,
            'critical_areas': recs_df[recs_df['priority'].isin(['CRITICAL', 'HIGH'])]
        }

    def generate_action_plan(self, df, aspect_col='Aspect', sentiment_col='Sentiment'):
        analysis = self.analyze_dataset(df, aspect_col, sentiment_col)
        action_plan = {
            'executive_summary': analysis['summary'],
            'immediate_actions': [],
            'short_term_actions': [],
            'monitoring_actions': []
        }
        
        for _, row in analysis['detailed_recommendations'].iterrows():
            item = {
                'area': f"{row['aspect']} ({row['sentiment']})",
                'affected_employees': f"{row['count']} reviews ({row['percentage']}%)",
                'priority': row['priority'],
                'recommended_actions': row['actions']
            }
            
            if row['priority'] in ['CRITICAL', 'HIGH']:
                action_plan['immediate_actions'].append(item)
            elif row['priority'] == 'MODERATE':
                action_plan['short_term_actions'].append(item)
            else:  # MAINTAIN
                action_plan['monitoring_actions'].append(item)
        
        return action_plan

# ==================== MODEL LOADING ====================
@st.cache_resource
def load_models():
    """Load the saved models and embeddings"""
    try:
        with st.spinner(" Loading models... This may take a moment..."):
            bert_model = SentenceTransformer('all-MiniLM-L6-v2')
            aspect_clf = joblib.load('aspect_clf.pkl')
            sentiment_clf = joblib.load('sentiment_clf.pkl')
            embeddings = np.load('embeddings.npy')
            synonym_dict = joblib.load('synonym_dict.joblib')
            
            return bert_model, aspect_clf, sentiment_clf, embeddings,synonym_dict
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None, None, None, None

# ==================== HELPER FUNCTIONS ====================

def normalize_spelling(text):
    replacements = {
        "cant": "cannot",
        "wont": "will not",
        "dont": "do not",
        "doesnt": "does not",
        "didnt": "did not",
        "shouldnt": "should not",
        "couldnt": "could not",
        "wouldnt": "would not",
        "isnt": "is not",
        "arent": "are not",
        "wasnt": "was not",
        "werent": "were not",
        "hasnt": "has not",
        "havent": "have not",
        "hadnt": "had not",
        "mustnt": "must not",
        "wfh":"work remotely"
    }
    for k, v in replacements.items():
        text = re.sub(rf"\b{k}\b", v, text)
    return text


def preprocessing(text):
    spell = SpellChecker()
    lemmatizer = WordNetLemmatizer()
    if not isinstance(text, str):
        return text
    
    #expand contraction
    text = contractions.fix(text)  # "can't" → "cannot"

    # Normalize informal spellings
    text = normalize_spelling(text)

    # handle emojis (replace with meaning)
    emojis = demoji.findall(text)
    for emoji in emojis:
        text = text.replace(emoji, " " + emojis[emoji].split(":")[0])

    #  Correct spelling
    corrected_words = []
    for word in text.split():
        # avoid breaking acronyms like "WFH"
        if len(word) > 2:  
            correct_word = spell.correction(word) or word
        else:
            correct_word = word
        corrected_words.append(correct_word)
    text = " ".join(corrected_words)

    # Lowercasing + regex cleaning
    text = text.lower()
    text = re.sub(r"http\S+", "", text)         # remove URLs
    text = re.sub(r"\s+", " ", text).strip()    # remove extra spaces

    return text

import re

SYNONYM_DICT = {
        # Working Hours
        'working hours': ['work hours', 'office hours', 'work schedule', 'shift timing', 'work time'],
        'overtime': ['extra hours', 'additional hours', 'extended hours', 'working late', 'OT', 'ot'],
        'shift': ['schedule', 'work shift', 'duty hours'],
        'long hours': ['extended hours', 'excessive hours', 'long working hours', 'extended work time', 'late hours','after hours','long hours'],
        '9 to 5': ['nine to five', 'office hours', 'standard hours', 'regular hours'],
        
        # Flexible Working Arrangement
        'work from home': ['wfh', 'WFH', 'working from home', 'work at home', 'working at home',
        'telework', 'teleworking', 'remote work', 'remote working', 'working remotely',
        'home based work', 'home based work', 'telecommuting', 'home office',
        'work remotely', 'remote setup', 'distance work', 'off-site work'],
        'flexible': ['flex', 'adaptable', 'adjustable', 'versatile', 'accommodating'],
        'hybrid': ['hybrid work', 'mixed mode', 'combined setup', 'blended arrangement'],
        'remote': ['distance work', 'off-site', 'work remotely', 'remote setup'],
        'flexibility': ['flex time', 'flexible schedule', 'work flexibility', 'scheduling flexibility'],
        'flexible working': [
        'flexible', 'flexibility', 'flex time', 'flextime', 'flexible schedule',
        'flexible hours', 'flex hours', 'work flexibility', 'flexible arrangement',
        'hybrid work', 'hybrid', 'mixed mode', 'blended arrangement'],
        
        # Workload
        'workload': ['work volume', 'job demands', 'work pressure', 'task load', 'work burden', 'job load'],
        'heavy workload': ['excessive work', 'overload', 'too much work', 'overwhelming tasks', 'high workload'],
        'busy': ['hectic', 'swamped', 'overloaded', 'overwhelmed', 'packed schedule','overwork'],
        'deadline': ['due date', 'time pressure', 'target date', 'time constraint'],
        'tasks': ['assignments', 'duties', 'responsibilities', 'work items', 'job tasks'],
        'pressure': ['stress', 'strain', 'demands', 'work stress', 'job pressure'],
        'manageable': ['reasonable', 'balanced', 'achievable', 'doable', 'sustainable'],
        'burnout': ['exhaustion', 'work fatigue', 'overwork', 'job stress', 'worn out'],
        'understaffed': ['understaffed', 'under staffed', 'not enough staff', 'short staffed',
        'lack of staff', 'insufficient staff', 'need more people', 'need more staff',
        'too few people', 'staffing issues', 'staffing shortage', 'manpower shortage',
        'not enough employees', 'team too small', 'need more help'],
        
        # Organizational Culture
        'culture': ['work environment', 'workplace culture', 'company culture', 'organizational environment', 'work atmosphere'],
        'toxic': ['negative', 'unhealthy', 'hostile', 'bad environment', 'poor culture'],
        'supportive': ['encouraging', 'helpful', 'collaborative', 'team-oriented', 'cooperative'],
        'management': ['leadership', 'supervisors', 'managers', 'higher-ups', 'boss', 'supervisor'],
        'team': ['colleagues', 'co-workers', 'teammates', 'work group', 'peers'],
        'appreciation': ['recognition', 'acknowledgment', 'praise', 'gratitude', 'value'],
        'respect': ['regard', 'consideration', 'dignity', 'mutual respect', 'professional courtesy'],
        'collaborative': ['team-oriented', 'cooperative', 'working together', 'partnership-focused'],
        'work environment': ['workplace', 'office setting', 'work setting', 'organizational climate', 'job environment'],
        'autonomy': ['independence', 'self-direction', 'freedom', 'decision-making power', 'empowerment']
    }

# Build reverse lookup (synonym -> canonical form)
REVERSE_SYNONYM_DICT = {}
for canonical, synonyms in SYNONYM_DICT.items():
    REVERSE_SYNONYM_DICT[canonical] = canonical  # Map to itself
    for syn in synonyms:
        REVERSE_SYNONYM_DICT[syn.lower()] = canonical

print(f" Loaded {len(SYNONYM_DICT)} canonical terms")
print(f" Total vocabulary covered: {len(REVERSE_SYNONYM_DICT)} terms (including synonyms)")


def normalize_with_synonyms(text):
    """Replace all synonyms with their canonical form"""
    text_lower = text.lower()
    
    # Sort by length (longest first) to handle multi-word phrases correctly
    sorted_terms = sorted(REVERSE_SYNONYM_DICT.keys(), key=len, reverse=True)
    
    for term in sorted_terms:
        # Use word boundaries to avoid partial matches
        pattern = r'\b' + re.escape(term) + r'\b'
        canonical = REVERSE_SYNONYM_DICT[term]
        text_lower = re.sub(pattern, canonical, text_lower)
    
    return text_lower

def get_bert_embedding(text, aspect):
    """Return embedding with synonym normalization"""
    # Normalize both text and aspect
    normalized_text = normalize_with_synonyms(text)
    normalized_aspect = normalize_with_synonyms(aspect)
    
    combined_text = f"{normalized_text} [SEP] {normalized_aspect}"
    
    # For sentence-transformers:
    embedding = st.session_state.bert_model.encode(combined_text, convert_to_numpy=True)
    
    return embedding

def predict_sentiment(text, aspect_clf, sentiment_clf):
    
    possible_aspects = ['Workload', 'Working Hours', 'Flexible Working Arrangement', 'Organizational Culture']
    
    # Apply preprocessing
    cleaned_text = preprocessing(text)
    
    # Get probabilities for all aspects
    aspect_probs = {}
    for asp in possible_aspects:
        emb = get_bert_embedding(cleaned_text, asp).reshape(1, -1)
        prob = aspect_clf.predict_proba(emb).max()
        aspect_probs[asp] = prob
    
    # Check if this is a multi-aspect review (threshold = 0.3)
    threshold = 0.3
    mentioned_aspects = {asp: prob for asp, prob in aspect_probs.items() if prob > threshold}
    
    # If only one aspect or all below threshold, use simple max
    if len(mentioned_aspects) <= 1:
        predicted_aspect = max(aspect_probs, key=aspect_probs.get)
        aspect_confidence = aspect_probs[predicted_aspect]
    
    # Multiple aspects detected - use semantic similarity
    else:
        # Aspect descriptions for semantic matching
        aspect_descriptions = {
            'Workload': 'work volume task load busy overwhelming too much work understaffing burnout stress pressure heavy workload',
            'Working Hours': 'working hours schedule overtime shift timing flexibility time management late hours after hours',
            'Flexible Working Arrangement': 'work from home remote work flexible location hybrid telework wfh working remotely flexibility',
            'Organizational Culture': 'company culture management leadership team environment respect fairness compensation recognition career growth pay salary benefits'
        }
        
        # Get review embedding
        review_emb = st.session_state.bert_model.encode(cleaned_text, convert_to_numpy=True)
        
        # Calculate semantic similarity for mentioned aspects
        similarity_scores = {}
        for aspect in mentioned_aspects.keys():
            aspect_desc_emb = st.session_state.bert_model.encode(
                aspect_descriptions[aspect], 
                convert_to_numpy=True
            )
            # Cosine similarity
            similarity = np.dot(review_emb, aspect_desc_emb) / (
                np.linalg.norm(review_emb) * np.linalg.norm(aspect_desc_emb)
            )
            similarity_scores[aspect] = similarity
        
        # Combine classifier probability (70%) + semantic similarity (30%)
        final_scores = {}
        for aspect in mentioned_aspects.keys():
            combined_score = 0.7 * aspect_probs[aspect] + 0.3 * similarity_scores[aspect]
            final_scores[aspect] = combined_score
        
        predicted_aspect = max(final_scores, key=final_scores.get)
        aspect_confidence = aspect_probs[predicted_aspect]
    
    # Predict sentiment using the detected aspect
    user_embedding = get_bert_embedding(cleaned_text, predicted_aspect).reshape(1, -1)
    predicted_sentiment = sentiment_clf.predict(user_embedding)[0]
    sentiment_proba = sentiment_clf.predict_proba(user_embedding)[0]
    sentiment_confidence = sentiment_proba.max()
    
    return predicted_aspect, predicted_sentiment, aspect_confidence, sentiment_confidence

def generate_text_report(df_results):
    report = []
    report.append("="*80)
    report.append("WORK-LIFE BALANCE SENTIMENT ANALYSIS REPORT")
    report.append("="*80)
    report.append(f"\nGenerated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"\nTotal Reviews Analyzed: {len(df_results)}")
    report.append("\n" + "="*80)
    report.append("SENTIMENT DISTRIBUTION")
    report.append("="*80)
    
    sentiment_counts = df_results['Sentiment'].value_counts()
    for sent, count in sentiment_counts.items():
        pct = (count / len(df_results)) * 100
        report.append(f"{sent:15s}: {count:5d} ({pct:5.1f}%)")
    
    report.append("\n" + "="*80)
    report.append("ASPECT DISTRIBUTION")
    report.append("="*80)
    
    aspect_counts = df_results['Aspect'].value_counts()
    for aspect, count in aspect_counts.items():
        pct = (count / len(df_results)) * 100
        report.append(f"{aspect:30s}: {count:5d} ({pct:5.1f}%)")
    
    report.append("\n" + "="*80)
    report.append("CRITICAL ISSUES (Negative Sentiment)")
    report.append("="*80)
    
    negative_df = df_results[df_results['Sentiment'] == 'Negative']
    if len(negative_df) > 0:
        neg_aspects = negative_df['Aspect'].value_counts()
        for aspect, count in neg_aspects.items():
            report.append(f"\n{aspect}: {count} negative reviews")
            sample_reviews = negative_df[negative_df['Aspect'] == aspect]['Review'].head(3)
            for idx, review in enumerate(sample_reviews, 1):
                preview = review[:100] + "..." if len(review) > 100 else review
                report.append(f"  {idx}. {preview}")
    else:
        report.append("\nNo negative reviews found!")
    
    report.append("\n" + "="*80)
    report.append("END OF REPORT")
    report.append("="*80)
    
    return "\n".join(report)

def create_complete_export(df_results, action_plan):
    """Generate a complete text report with everything"""
    report_lines = []
    
    # Header
    report_lines.append("="*80)
    report_lines.append("WORK-LIFE BALANCE - COMPLETE ANALYSIS REPORT")
    report_lines.append("="*80)
    report_lines.append(f"\nGenerated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Executive Summary
    report_lines.append("\n" + "="*80)
    report_lines.append("EXECUTIVE SUMMARY")
    report_lines.append("="*80)
    report_lines.append(f"\nTotal Reviews Analyzed: {len(df_results)}")
    
    sentiment_counts = df_results['Sentiment'].value_counts()
    report_lines.append(f"Positive Reviews: {sentiment_counts.get('Positive', 0)} ({sentiment_counts.get('Positive', 0)/len(df_results)*100:.1f}%)")
    report_lines.append(f"Neutral Reviews: {sentiment_counts.get('Neutral', 0)} ({sentiment_counts.get('Neutral', 0)/len(df_results)*100:.1f}%)")
    report_lines.append(f"Negative Reviews: {sentiment_counts.get('Negative', 0)} ({sentiment_counts.get('Negative', 0)/len(df_results)*100:.1f}%)")
    
    if action_plan:
        health = action_plan['executive_summary']['overall_health']
        report_lines.append(f"\nOrganizational Health Score: {health['score']}/100 ({health['status']})")
    
    # Aspect Breakdown
    report_lines.append("\n" + "="*80)
    report_lines.append("ASPECT-SENTIMENT BREAKDOWN")
    report_lines.append("="*80)
    
    aspect_sentiment = df_results.groupby(['Aspect', 'Sentiment']).size().reset_index(name='Count')
    for _, row in aspect_sentiment.iterrows():
        pct = (row['Count'] / len(df_results) * 100)
        report_lines.append(f"\n{row['Aspect']} - {row['Sentiment']}: {row['Count']} reviews ({pct:.1f}%)")
    
    # Action Plan
    if action_plan:
        report_lines.append("\n" + "="*80)
        report_lines.append("HR ACTION PLAN")
        report_lines.append("="*80)
        
        # Critical Actions
        if action_plan.get('immediate_actions'):
            report_lines.append("\n--- IMMEDIATE ACTIONS (CRITICAL & HIGH PRIORITY) ---")
            for item in action_plan['immediate_actions']:
                report_lines.append(f"\n[{item['priority']}] {item['area']}")
                report_lines.append(f"Affected: {item['affected_employees']}")
                report_lines.append("Recommended Actions:")
                for action in item['recommended_actions']:
                    report_lines.append(f"  • {action}")

        if action_plan.get('short_term_actions'):
            report_lines.append("\n--- SHORT TERM ACTIONS  ---")
            for item in action_plan['short_term_actions']:
                report_lines.append(f"\n[{item['priority']}] {item['area']}")
                report_lines.append(f"Affected: {item['affected_employees']}")
                report_lines.append("Recommended Actions:")
                for action in item['recommended_actions']:
                    report_lines.append(f"  • {action}")


        elif action_plan.get('monitoring_actions'):
            report_lines.append("\n--- MAINTAIN ---")
            for item in action_plan['monitoring_actions']:
                report_lines.append(f"\n[{item['priority']}] {item['area']}")
                report_lines.append(f"Affected: {item['affected_employees']}")
                report_lines.append("Recommended Actions:")
                for action in item['recommended_actions']:
                    report_lines.append(f"  • {action}")


    # Detailed Results Table
    report_lines.append("\n" + "="*80)
    report_lines.append("DETAILED REVIEW RESULTS")
    report_lines.append("="*80)
    report_lines.append("\nReview | Aspect | Sentiment | Aspect Conf. | Sentiment Conf.")
    report_lines.append("-" * 80)
    
    for _, row in df_results.iterrows():
        review_preview = row['Review'][:60] + "..." if len(row['Review']) > 60 else row['Review']
        report_lines.append(f"{review_preview} | {row['Aspect']} | {row['Sentiment']} | "
                          f"{row['Aspect_Confidence']:.1%} | {row['Sentiment_Confidence']:.1%}")
    
    report_lines.append("\n" + "="*80)
    report_lines.append("END OF REPORT")
    report_lines.append("="*80)
    
    return "\n".join(report_lines)


def create_excel_package(df_results, action_plan):
    """Create comprehensive Excel file with multiple sheets"""
    excel_buffer = io.BytesIO()
    
    with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
        # Sheet 1: Raw Results
        export_df = df_results[['Review', 'Aspect', 'Sentiment', 'Aspect_Confidence', 'Sentiment_Confidence']].copy()
        export_df['Aspect_Confidence'] = export_df['Aspect_Confidence'].apply(lambda x: f"{x:.2%}")
        export_df['Sentiment_Confidence'] = export_df['Sentiment_Confidence'].apply(lambda x: f"{x:.2%}")
        export_df.to_excel(writer, index=False, sheet_name='Results')
        
        # Sheet 2: Summary Statistics
        sentiment_counts = df_results['Sentiment'].value_counts().reset_index()
        sentiment_counts.columns = ['Sentiment', 'Count']
        sentiment_counts['Percentage'] = (sentiment_counts['Count'] / len(df_results) * 100).round(1)
        sentiment_counts.to_excel(writer, index=False, sheet_name='Summary')
        
        # Sheet 3: Aspect-Sentiment Breakdown
        aspect_summary = df_results.groupby(['Aspect', 'Sentiment']).size().reset_index(name='Count')
        aspect_summary['Percentage'] = (aspect_summary['Count'] / len(df_results) * 100).round(1)
        aspect_summary.to_excel(writer, index=False, sheet_name='Breakdown')
        
        # Sheet 4: Action Plan
        if action_plan:
            action_items = []
            
            # Immediate actions
            for item in action_plan.get('immediate_actions', []):
                for action in item['recommended_actions']:
                    action_items.append({
                        'Priority': item['priority'],
                        'Area': item['area'],
                        'Action': action,
                        'Affected': item['affected_employees']
                    })
            
            if action_items:
                action_df = pd.DataFrame(action_items)
                action_df.to_excel(writer, index=False, sheet_name='Action_Plan')
    
    excel_buffer.seek(0)
    return excel_buffer

# ==================== MAIN APP ====================
def main():
    # Header
    st.markdown('<h1 class="main-header"> Work-Life Balance Sentiment Analysis</h1>', unsafe_allow_html=True)
    st.markdown("### Aspect-Based Sentiment Analysis on Employee Feedback on Work Life Balance")
    
    # Load models
    if not st.session_state.model_loaded:
        bert_model, aspect_clf, sentiment_clf, embeddings, SYNONYM_DICT = load_models()
        if all([bert_model is not None, aspect_clf is not None, sentiment_clf is not None, embeddings is not None, SYNONYM_DICT is not None]):
            st.session_state.bert_model = bert_model
            st.session_state.aspect_clf = aspect_clf
            st.session_state.sentiment_clf = sentiment_clf
            st.session_state.embeddings = embeddings
            st.session_state.SYNONYM_DICT = SYNONYM_DICT
            st.session_state.model_loaded = True
    

            # Build reverse lookup dictionary
            REVERSE_SYNONYM_DICT = {}
            for canonical, synonyms in SYNONYM_DICT.items():
                REVERSE_SYNONYM_DICT[canonical] = canonical
                for syn in synonyms:
                    REVERSE_SYNONYM_DICT[syn.lower()] = canonical
        
            st.session_state.REVERSE_SYNONYM_DICT = REVERSE_SYNONYM_DICT
            st.session_state.model_loaded = True
        
            st.success(" Models loaded successfully!")

        else:
            st.error(" Failed to load models. Please check your model files.")
            return
    
    # Initialize recommendation engine
    rec_engine = WLBRecommendationEngine()
    
    with st.sidebar:
        # Header with gradient effect
        st.markdown("""
        <div style='text-align: center; padding: 20px 0;'>
            <img src='https://img.icons8.com/fluency/96/000000/brain.png' width='80'/>
            <h2 style='margin-top: 10px; color: #1f77b4;'>WLB Analyzer</h2>
            <p style='color: #666; font-size: 14px;'>Machine Learning-Powered Review Analysis</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Model Information
        with st.expander(" **Machine Learning Model Information**", expanded=True):
            st.markdown("""
            **Core Technologies:**
            -  **BERT Transformer** - Deep text understanding
            -  **Aspect and Sentiment Classification** - Precise categorization
            -  **Statistical Analysis** - Data-driven insights
            """)
        
        # Analysis Metrics
        with st.expander(" **Analysis Metrics**", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Aspects", "4", help="Work aspects analyzed")
                st.metric("Sentiments", "3", help="Positive, Neutral, Negative")
            with col2:
                reviews_count = len(st.session_state.bulk_results) if st.session_state.bulk_results is not None else 0
                st.metric("Reviews", reviews_count, help="Total reviews analyzed")
                
                if reviews_count > 0:
                    avg_confidence = float(st.session_state.bulk_results['Overall_Confidence'].mean() or 0)
                    st.metric("Avg Confidence", f"{avg_confidence:.1%}", help="Model confidence")
        
        # WLB Determinants Guide
        with st.expander(" **WLB Determinants**"):
            st.markdown("""
            1. **Working Hours** - overtime
            2. **Flexible Working Arrangement** - WFH options, hybrid arrangements
            3. **Organizational Culture** - Leadership Practice, Norms
            4. **Workload** - Task volume, stress levels, deadlines
            """)
        
        st.markdown("---")
        
        # Tips Section
        with st.expander(" **Usage Tips**"):
            st.markdown("""
            - Analyze single reviews for quick insights
            - Upload CSV with 'review' column
            - Download results for reporting
            """)
        
        # Footer
        st.markdown("---")
        st.markdown("""
        <div style='text-align: center; color: #888; font-size: 12px;'>
            <p>Powered by BERT & Machine Learning</p>
            <p>Nurul Izzah Rosman - 21001147</p>
            <p>Version 1.0</p>
        </div>
        """, unsafe_allow_html=True)


    # Main content tabs
    tab1, tab2 = st.tabs([" Single Review", " Bulk Analysis, Dashboard and Recommendation "])
    
    # Tab 1: Test Review (Keep existing code - not showing here for brevity)
    with tab1:
        st.markdown("## Analyze a Single Review")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            example_reviews = [
                "I cannot go home at the actual time",
                "The flexible working hours are amazing",
                "Too much workload, no work-life balance",
                "Management doesn't respect personal time",
                "Great culture that values employee wellbeing"
            ]
            
            selected_example = st.selectbox("Try an example review:", [""] + example_reviews, key="example_selector")
            
            if 'review_text' not in st.session_state:
                st.session_state.review_text = ""
            
            if selected_example and selected_example != st.session_state.review_text:
                st.session_state.review_text = selected_example
            
            review_text = st.text_area("Or enter your own review:", value=st.session_state.review_text, height=150,
                                       placeholder="Example: I have to work overtime every day...", key="review_input")
            
            col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
            with col_btn1:
                analyze_btn = st.button(" Analyze Review", type="primary", use_container_width=True)
            with col_btn2:
                clear_btn = st.button(" Clear", use_container_width=True)
        
        with col2:
            st.markdown("### Quick Tips")
            st.info(" **Best Results:**\n- Be specific about the issue\n- Mention concrete examples\n- Focus on work-life aspects")
        
        if clear_btn:
            st.session_state.predictions = None
            st.session_state.review_text = ""
            st.rerun()
        
        if analyze_btn and review_text.strip():
            with st.spinner(" Analyzing review..."):
                progress_bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.01)
                    progress_bar.progress(i + 1)
                
                aspect, sentiment, aspect_conf, sentiment_conf = predict_sentiment(
                    review_text, st.session_state.aspect_clf, st.session_state.sentiment_clf
                )
                
                rec = rec_engine.get_single_feedback_recommendations(aspect, sentiment)
                
                st.session_state.predictions = {
                    'aspect': aspect,
                    'sentiment': sentiment,
                    'aspect_confidence': aspect_conf,
                    'sentiment_confidence': sentiment_conf,
                    'review': review_text,
                    'recommendations': rec
                }
        
        # Display results
        if st.session_state.predictions:
            pred = st.session_state.predictions
            st.markdown("---")
            st.markdown("##  Analysis Results")
            
            col1, col2 = st.columns(2)
            sentiment_colors = {'Positive': "#689E85", 'Neutral': "#CFB54D", 'Negative': '#FCA5A5'}
            
            with col1:
                st.markdown(f"""<div class="metric-card">
                    <h3 style="margin:0; font-size:1rem;">Detected Aspect</h3>
                    <h2 style="margin:0.5rem 0; font-size:1.8rem;">{pred['aspect']}</h2>
                    <div style="opacity:0.8;">Confidence: {pred['aspect_confidence']:.1%}</div>
                </div>""", unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""<div class="metric-card" style="background: linear-gradient(135deg, {sentiment_colors[pred['sentiment']]} 0%, {sentiment_colors[pred['sentiment']]}dd 100%);">
                    <h3 style="margin:0; font-size:1rem;">Sentiment</h3>
                    <h2 style="margin:0.5rem 0; font-size:1.8rem;">{pred['sentiment']}</h2>
                    <div style="opacity:0.8;">Confidence: {pred['sentiment_confidence']:.1%}</div>
                </div>""", unsafe_allow_html=True)
            
            st.markdown("###  Recommended Actions")
            for i, rec in enumerate(pred['recommendations'], 1):
                st.markdown(f'<div class="recommendation-card"><strong>Action {i}:</strong> {rec}</div>', unsafe_allow_html=True)
    
    # Tab 2: Bulk Analysis (Keep existing code - continues below...)
    with tab2:
        st.markdown("##  Bulk Review Analysis")
        st.markdown("### Upload CSV or Excel File")
        st.info("Upload a CSV/Excel file to analyze them all at once!")
       
        bulk_reviews = []
        st.caption("Your file should have a column named 'Review', 'review', 'Text', 'Comment', or 'Feedback'")
        
        uploaded_file = st.file_uploader("Choose a file", type=['csv', 'xlsx', 'xls'])
        
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.csv'):
                    df_upload = pd.read_csv(uploaded_file)
                else:
                    df_upload = pd.read_excel(uploaded_file)
                
                review_col = None
                for col in df_upload.columns:
                    if col.lower() in ['review', 'reviews', 'text', 'comment', 'feedback']:
                        review_col = col
                        break
                
                if review_col:
                    bulk_reviews = df_upload[review_col].dropna().tolist()
                    st.success(f"✅ Successfully loaded {len(bulk_reviews)} reviews from column: **{review_col}**")
                    
                    with st.expander(" Preview first 5 reviews"):
                        for i, rev in enumerate(bulk_reviews[:5], 1):
                            st.write(f"**{i}.** {rev}")
                else:
                    st.error(" Could not find a review column.")
                    st.caption("Available columns: " + ", ".join(df_upload.columns.tolist()))
            except Exception as e:
                st.error(f" Error reading file: {str(e)}")
    
        col1, col2 = st.columns(2)
        with col1:
            analyze_bulk_btn = st.button(" Analyze All Reviews", type="primary", 
                                        disabled=len(bulk_reviews) == 0, use_container_width=True)
        
        with col2:
            if st.button(" Clear Results", use_container_width=True):
                st.session_state.bulk_results = None
                st.session_state.recommendation_analysis = None
                st.rerun()
        
        if analyze_bulk_btn and bulk_reviews:
            st.markdown("###  Processing Reviews...")
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            results = []
            total = len(bulk_reviews)
            
            for idx, review in enumerate(bulk_reviews):
                status_text.text(f"Analyzing review {idx + 1} of {total}... ({((idx + 1)/total*100):.1f}%)")
                progress_bar.progress((idx + 1) / total)
                
                try:
                    aspect, sentiment, aspect_conf, sentiment_conf = predict_sentiment(
                        review, st.session_state.aspect_clf, st.session_state.sentiment_clf
                    )
                    
                    results.append({
                        'Review': review,
                        'Review_Preview': review[:80] + '...' if len(review) > 80 else review,
                        'Aspect': aspect,
                        'Sentiment': sentiment,
                        'Aspect_Confidence': aspect_conf,
                        'Sentiment_Confidence': sentiment_conf,
                        'Overall_Confidence': (aspect_conf + sentiment_conf) / 2
                    })
                except Exception as e:
                    results.append({
                        'Review': review,
                        'Review_Preview': review[:80] + '...' if len(review) > 80 else review,
                        'Aspect': 'Error',
                        'Sentiment': 'Error',
                        'Aspect_Confidence': 0,
                        'Sentiment_Confidence': 0,
                        'Overall_Confidence': 0
                    })
            
            status_text.text(" Analysis complete!")
            time.sleep(0.5)
            status_text.empty()
            progress_bar.empty()
            
            st.session_state.bulk_results = pd.DataFrame(results)
            
            # Generate recommendation analysis
            st.session_state.recommendation_analysis = rec_engine.analyze_dataset(st.session_state.bulk_results)
            
            st.success(f" Successfully analyzed {len(results)} reviews!")
        
        # Display results (keeping visualization code from original - charts, table, download buttons)
        if st.session_state.bulk_results is not None:
            df_results = st.session_state.bulk_results
            
            st.markdown("---")
            st.markdown("##  Bulk Analysis Results")
            
            if st.session_state.recommendation_analysis is None:
                    st.info("👆 Please analyze reviews in the **Bulk Analysis** first to see the dashboard.")
                    st.markdown("###  Quick Start")
                    st.markdown("""
                    1. Upload a CSV/Excel file or paste reviews
                    3. Click **Analyze All Reviews**
                    4. Your personalized dashboard will appear
                    """)
            else:
                analysis = st.session_state.recommendation_analysis
                summary = analysis['summary']
                health = summary['overall_health']
                
                #  MERGED: Combined Bulk Results and Dashboard
            if st.session_state.bulk_results is not None:
                df_results = st.session_state.bulk_results
                analysis = st.session_state.recommendation_analysis
            
                
                #  Single merged metrics section
                col1, col2, col3, col4, col5 = st.columns(5)
                
                sentiment_counts = df_results['Sentiment'].value_counts()
                
                with col1:
                    st.markdown(f"""
                        <div class="metric-card" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);">
                            <h3 style="margin:0; font-size:1.5rem;">Total Reviews</h3>
                            <h1 style="margin:0.5rem 0; font-size:2rem;">{len(df_results)}</h1>
                            <div style="opacity:0.9; font-size:0.85rem;">Analyzed</div>
                        </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    pos_count = sentiment_counts.get('Positive', 0)
                    pos_pct = (pos_count/len(df_results)*100) if len(df_results) > 0 else 0
                    st.markdown(f"""
                        <div class="metric-card" style="background: linear-gradient(135deg, #10b981 0%, #059669 70%);">
                            <h3 style="margin:0; font-size:1.5rem;">Positive</h3>
                            <h1 style="margin:0.5rem 0; font-size:2rem;">{pos_pct:.1f}%</h1>
                            <div style="opacity:0.9; font-size:0.85rem;">{pos_count} reviews</div>
                        </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    neg_count = sentiment_counts.get('Negative', 0)
                    neg_pct = (neg_count/len(df_results)*100) if len(df_results) > 0 else 0
                    st.markdown(f"""
                        <div class="metric-card" style="background: linear-gradient(135deg, #f093fb 50%, #f5576c 100%);">
                            <h3 style="margin:0; font-size:1.5rem;">Negative</h3>
                            <h1 style="margin:0.5rem 0; font-size:2rem;">{summary['negative_percentage']}%</h1>
                            <div style="opacity:0.9; font-size:0.85rem;">{summary['negative_reviews']:,} reviews</div>
                        </div>
                    """, unsafe_allow_html=True)
            
                
                with col4:
                    if analysis:
                        health = analysis['summary']['overall_health']
                        health_colors = {'HEALTHY': '#10b981', 'MODERATE': '#f59e0b', 'AT RISK': '#f97316', 'CRITICAL': '#ef4444'}
                        health_color = health_colors.get(health['status'], '#667eea')
                        
                        st.markdown(f"""
                            <div class="metric-card" style="background: linear-gradient(135deg, {health_color} 0%, {health_color}dd 100%);">
                                <h3 style="margin:0; font-size:1.5rem;">Health Score</h3>
                                <h1 style="margin:0.5rem 0; font-size:2rem;">{health['score']}</h1>
                                <div style="opacity:0.9; font-size:0.85rem;">{health['status'].lower()}</div>
                            </div>
                        """, unsafe_allow_html=True)
                with col5:
                    critical_count = len(analysis['critical_areas'])
                    st.markdown(f"""
                        <div class="metric-card" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
                            <h3 style="margin:0;font-size:1.5rem;">Critical Issues</h3>
                            <h1 style="margin:0.5rem 0; font-size:2rem;">{critical_count}</h1>
                            <div style="opacity:0.9;font-size:0.85rem;">Need Action</div>
                        </div>
                        """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
            
                # Health score color
                health_colors = {
                    'HEALTHY': '#10b981',
                    'MODERATE': '#f59e0b',
                    'AT RISK': '#f97316',
                    'CRITICAL': '#ef4444'
                }
                health_color = health_colors.get(health['status'], '#667eea')
            
            
            # Visualizations
            st.markdown("###  Aspect-Sentiment Breakdown")

            # Add filters at the top
            st.markdown("####  Filters")
            filter_col1, filter_col2, filter_col3 = st.columns(3)

            with filter_col1:
                # Multi-select for aspects
                all_aspects = sorted(df_results['Aspect'].unique().tolist())
                selected_aspects = st.multiselect(
                    'Filter by Aspect(s):',
                    options=all_aspects,
                    default=all_aspects,
                    help="Select one or more aspects to analyze"
                )

            with filter_col2:
                # Multi-select for sentiments
                all_sentiments = sorted(df_results['Sentiment'].unique().tolist())
                selected_sentiments = st.multiselect(
                    'Filter by Sentiment(s):',
                    options=all_sentiments,
                    default=all_sentiments,
                    help="Select one or more sentiments to analyze"
                )

            with filter_col3:
                # Confidence threshold filter
                min_confidence = st.slider(
                    'Minimum Confidence:',
                    0.0, 1.0, 0.0, 0.05,
                    help="Filter reviews by confidence score"
                )

            # Apply filters to dataframe
            filtered_df = df_results.copy()

            if selected_aspects:
                filtered_df = filtered_df[filtered_df['Aspect'].isin(selected_aspects)]
            else:
                filtered_df = pd.DataFrame()  # Empty if nothing selected

            if selected_sentiments:
                filtered_df = filtered_df[filtered_df['Sentiment'].isin(selected_sentiments)]
            else:
                filtered_df = pd.DataFrame()  # Empty if nothing selected

            if min_confidence > 0:
                filtered_df = filtered_df[filtered_df['Overall_Confidence'] >= min_confidence]

            # Show count of filtered results
            if not filtered_df.empty:
                st.info(f" Showing {len(filtered_df)} of {len(df_results)} reviews")
            else:
                st.warning(" No reviews match the selected filters. Please adjust your selection.")

            st.markdown("---")

            # Charts with filtered data
            col1, col2 = st.columns(2)

            with col1:
                if not filtered_df.empty:
                    aspect_counts = filtered_df['Aspect'].value_counts().reset_index()
                    aspect_counts.columns = ['Aspect', 'Count']
                    fig_asp = px.bar(aspect_counts, x='Aspect', y='Count', title=' Aspect Distribution',
                                    color='Count', color_continuous_scale='Viridis', height=350)
                    fig_asp.update_layout(showlegend=False)
                    st.plotly_chart(fig_asp, use_container_width=True)
                else:
                    st.warning("No data to display")

            with col2:
                if not filtered_df.empty:
                    fig_sent = px.pie(filtered_df, names='Sentiment', title=' Sentiment Distribution',
                                    color='Sentiment', color_discrete_map={'Positive': "#63C786", 'Neutral': "#E2CB70", 'Negative': "#A92626"},
                                    height=350)
                    fig_sent.update_traces(textposition='inside', textinfo='percent+label')
                    st.plotly_chart(fig_sent, use_container_width=True)
                else:
                    st.warning("No data to display")

            st.markdown("---")
            col1, col2, col3 = st.columns(3)

            with col1:
                if not filtered_df.empty:
                    aspect_sentiment = filtered_df.groupby(['Aspect', 'Sentiment']).size().reset_index(name='Count')
                    fig_breakdown = px.bar(aspect_sentiment, x='Aspect', y='Count', color='Sentiment',
                                        title='Detailed Aspect-Sentiment Analysis',
                                        color_discrete_map={'Positive': '#10b981', 'Neutral': '#f59e0b', 'Negative': '#ef4444'},
                                        barmode='group', height=400)
                    st.plotly_chart(fig_breakdown, use_container_width=True)
                else:
                    st.warning("No data to display")
                
            with col2:
                # Only show negative reviews chart when "Negative" is selected in sentiment filter
                if 'Negative' in selected_sentiments:
                    # Use filtered_df instead of combinations to respect all filters including confidence
                    negative_filtered = filtered_df[filtered_df['Sentiment'] == 'Negative']
                    
                    if not negative_filtered.empty:
                        negative_counts = negative_filtered['Aspect'].value_counts().reset_index()
                        negative_counts.columns = ['Aspect', 'count']
                        negative_counts = negative_counts.sort_values('count', ascending=True)
                        
                        fig3 = go.Figure(go.Bar(
                            x=negative_counts['count'], 
                            y=negative_counts['Aspect'], 
                            orientation='h',
                            marker=dict(color=negative_counts['count'], colorscale='Reds', showscale=True, colorbar=dict(title="Count")),
                            text=negative_counts['count'], 
                            textposition='outside'
                        ))
                        fig3.update_layout(
                            title='Negative Reviews by Aspect', 
                            xaxis_title='Number of Reviews',
                            height=400, 
                            template="plotly_white"
                        )
                        st.plotly_chart(fig3, use_container_width=True)
                    else:
                        st.success(" No negative reviews found for selected filters!")
                else:
                    # Show informative message when Negative is not selected
                    st.info("""
                     **Negative Reviews Analysis**
                    
                    This chart shows negative feedback insights. 
                    
                    To view this analysis, please include "Negative" in your sentiment filter above.
                    
                    """)

            with col3:
               # Priority distribution with filtered data
                if st.session_state.recommendation_analysis is None:
                    st.info("No priority data available") # Fallback if analysis hasn't run
                
                elif not filtered_df.empty and 'priority' in analysis['detailed_recommendations'].columns:
                    filtered_recs = analysis['detailed_recommendations'].copy()
                    
                    if selected_aspects:
                        filtered_recs = filtered_recs[filtered_recs['aspect'].isin(selected_aspects)]
                    
                    #Filter recommendations by selected sentiments (NEW step)
                    if selected_sentiments:
                        filtered_recs = filtered_recs[filtered_recs['sentiment'].isin(selected_sentiments)]
                    
                    # Check if there are any results remaining after filtering
                    if not filtered_recs.empty:
                        priority_counts = filtered_recs['priority'].value_counts().reset_index()
                        priority_counts.columns = ['Priority', 'Count']
                        
                        # Note: Changed 'MEDIUM' to 'MODERATE' and added 'MAINTAIN'
                        color_map = {'CRITICAL': '#ef4444', 'HIGH': "#ECD36F",  
                                    'MODERATE': "#6e9dd9", 'MAINTAIN': '#10b981'}
                                    
                        # Filter the color map to only include priorities present in the data to avoid errors
                        filtered_color_map = {k: v for k, v in color_map.items() if k in priority_counts['Priority'].unique()}

                        fig2 = px.pie(priority_counts, values='Count', names='Priority', title='🎯 Priority Distribution',
                                    color='Priority', color_discrete_map=filtered_color_map,
                                    height=400)
                        fig2.update_traces(textposition='inside', textinfo='percent+label')
                        st.plotly_chart(fig2, use_container_width=True)
                    else:
                        st.info("No priority data for selected filters. (Try selecting Positive/Neutral for 'MAINTAIN')")

                else:
                    st.info("No priority data available") # Fallback for no analysis/empty df
                        
            
            # Results table with filtered data
            st.markdown("###  Detailed Results Table")
            if not filtered_df.empty:
                display_df = filtered_df.copy()
                display_df['Aspect_Confidence'] = display_df['Aspect_Confidence'].apply(lambda x: f"{x:.2%}")
                display_df['Sentiment_Confidence'] = display_df['Sentiment_Confidence'].apply(lambda x: f"{x:.2%}")
                display_df['Overall_Confidence'] = display_df['Overall_Confidence'].apply(lambda x: f"{x:.2%}")
                
                display_df_table = display_df[['Review_Preview', 'Aspect', 'Sentiment', 'Aspect_Confidence', 'Sentiment_Confidence', 'Overall_Confidence']].copy()
                display_df_table.columns = ['Review', 'Aspect', 'Sentiment', 'Aspect Conf.', 'Sentiment Conf.', 'Overall Conf.']
                
                def highlight_sentiment(row):
                    colors = {'Positive': 'background-color: #d1fae5; color: #065f46',
                            'Neutral': 'background-color: #fef3c7; color: #78350f',
                            'Negative': 'background-color: #fee2e2; color: #991b1b'}
                    sentiment = row['Sentiment']
                    return [colors.get(sentiment, '') if col == 'Sentiment' else '' for col in row.index]
                
                styled_df = display_df_table.style.apply(highlight_sentiment, axis=1)
                st.dataframe(styled_df, use_container_width=True, height=400)
            else:
                st.warning("No reviews match the selected filters. Please adjust your selection above.")
                        
        # Tab 4: Recommendations - DYNAMIC VERSION
        
            st.markdown("##  Action Plan")
            
            if st.session_state.recommendation_analysis is None:
                st.info(" Please analyze reviews in the **Bulk Analysis** first to see recommendations.")
                st.markdown("###  Quick Start")
                st.markdown("""
                1. Upload a CSV/Excel file or paste reviews
                3. Click **Analyze All Reviews**
                4. Your personalized action plan will appear
                """)
            else:
                action_plan = rec_engine.generate_action_plan(st.session_state.bulk_results)

                # Critical Priority Actions
                if action_plan['immediate_actions']:
                    for item in action_plan['immediate_actions']:
                        if item['priority'] == 'CRITICAL':
                            st.markdown(f"""
                            <div style="border-left: 5px solid #ef4444; padding: 1.5rem; background: #fee2e2; border-radius: 0.5rem; margin: 1rem 0;">
                                <h3 style="color: #991b1b; margin-top: 0;"> CRITICAL: {item['area']}</h3>
                                <p style="color: #7f1d1d; margin-bottom: 1rem;"><strong>{item['affected_employees']}</strong> - Immediate action required</p>
                                <div style="background: white; padding: 1rem; border-radius: 0.5rem;">
                                    <h4 style="color: #991b1b;">Key Actions:</h4>
                                    <ul style="color: #7f1d1d;">
                                        {''.join([f'<li>{action}</li>' for action in item['recommended_actions']])}
                                    </ul>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                
                # High Priority Actions
                high_priority = [item for item in action_plan['immediate_actions'] if item['priority'] == 'HIGH']
                if high_priority:
                    st.markdown("###  High Priority Actions")
                    for idx, item in enumerate(high_priority):

                            st.markdown(f"""
                            <div style="border-left: 5px solid #f59e0b; padding: 1.5rem; background: #fef3c7; border-radius: 0.5rem; margin: 1rem 0;">
                                <h3 style="color: #92400e; margin-top: 0;"> HIGH: {item['area']}</h3>
                                <p style="color: #78350f; margin-bottom: 1rem;"><strong>{item['affected_employees']}</strong></p>
                                <div style="background: white; padding: 1rem; border-radius: 0.5rem;">
                                    <h4 style="color: #92400e;">Key Actions:</h4>
                                    <ul style="color: #78350f; font-size: 1rem;">
                                        {''.join([f'<li>{action}</li>' for action in item['recommended_actions'][:4]])}
                                    </ul>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)


                    # Moderate Priority Actions
                moderate_actions = [item for item in action_plan['short_term_actions'] if item['priority'] == 'MODERATE']
                if moderate_actions:
                    st.markdown("###  Moderate Priority Actions")
                    for item in moderate_actions:
                        st.markdown(f"""
                        <div style="border-left: 5px solid #3b82f6; padding: 1.5rem; background: #dbeafe; border-radius: 0.5rem; margin: 1rem 0;">
                            <h3 style="color: #1e3a8a; margin-top: 0;"> MODERATE: {item['area']}</h3>
                            <p style="color: #1e40af; margin-bottom: 1rem;"><strong>{item['affected_employees']}</strong></p>
                            <div style="background: white; padding: 1rem; border-radius: 0.5rem;">
                                <h4 style="color: #1e3a8a;">Key Actions:</h4>
                                <ul style="color: #1e40af;">
                                    {''.join([f'<li>{action}</li>' for action in item['recommended_actions'][:3]])}
                                </ul>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                # Maintain Priority (Monitoring) Actions
                maintain_actions = [item for item in action_plan['monitoring_actions'] if item['priority'] == 'MAINTAIN']
                if maintain_actions:
                    st.markdown("###  Maintain & Monitoring Actions")
                    for item in maintain_actions:
                        st.markdown(f"""
                        <div style="border-left: 5px solid #10b981; padding: 1.5rem; background: #d1fae5; border-radius: 0.5rem; margin: 1rem 0;">
                            <h3 style="color: #065f46; margin-top: 0;"> MAINTAIN: {item['area']}</h3>
                            <p style="color: #047857; margin-bottom: 1rem;"><strong>{item['affected_employees']}</strong> - Continue good practices</p>
                            <div style="background: white; padding: 1rem; border-radius: 0.5rem;">
                                <h4 style="color: #065f46;">Key Actions:</h4>
                                <ul style="color: #047857;">
                                    {''.join([f'<li>{action}</li>' for action in item['recommended_actions'][:2]])}
                                </ul>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("###  Export Complete Package")
            st.info(" Download comprehensive analysis with results, charts, and action plan")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Get action plan if available
                action_plan_data = None
                if st.session_state.recommendation_analysis is not None:
                    # Generate action plan
                    action_plan_data = rec_engine.generate_action_plan(df_results)
                
                # Text Report
                complete_report = create_complete_export(df_results, action_plan_data)
                st.download_button(
                    label=" Download Complete Report (TXT)",
                    data=complete_report,
                    file_name=f"complete_analysis_{time.strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                    use_container_width=True,
                    help="Includes summary, breakdown, action plan, and detailed results"
                )
            
            with col2:
                # Excel Package
                excel_package = create_excel_package(df_results, action_plan_data)
                st.download_button(
                    label=" Download Complete Package (Excel)",
                    data=excel_package,
                    file_name=f"complete_analysis_{time.strftime('%Y%m%d_%H%M%S')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                    help="Multi-sheet Excel with results, summary, breakdown, and action plan"
                )
        
                      
if __name__ == "__main__":
    main()