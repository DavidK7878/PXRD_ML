# 🔒 Security Guidelines

This repository has been configured to protect sensitive information like API keys.

## 🚨 Before Pushing to GitHub

### ✅ Security Checklist

- [x] **API keys removed** from all tracked files
- [x] **`.env` file deleted** (contains actual API keys)
- [x] **`.env.example` created** with safe template
- [x] **`.gitignore` configured** to exclude sensitive files
- [x] **Documentation updated** with setup instructions

### 🔍 Verification Commands

Before pushing, run these commands to verify security:

```bash
# Check for actual API keys (should return nothing)
grep -r "sk-ant-\|sk-proj-" --exclude-dir=.git . | grep -v "example\|template"

# Verify .env is not present
ls -la .env 2>/dev/null && echo "❌ Remove .env file!" || echo "✅ .env file not found"

# Check .gitignore includes .env
grep ".env" .gitignore && echo "✅ .env in gitignore" || echo "❌ Add .env to gitignore"
```

## 🛡️ Protected Files

The following files are automatically excluded from git:

### Environment & Secrets
- `.env` - Contains actual API keys
- `.env.local`, `.env.production` - Environment variants
- `*.key`, `*.token` - Authentication files
- `.anthropic_key`, `.openai_key` - Key files

### Generated Data
- `data/processed/*.json` - Processed PDF data
- `data/output/*.json` - Analysis outputs
- `outputs/*.html`, `outputs/*.json` - Generated reports
- `temp_images/` - Extracted images
- `*analysis*.txt` - Analysis result files

### Sensitive Analysis Files
- `raw_analysis_*.txt` - Raw LLM responses
- `direct_analysis_*.json` - Analysis outputs
- `vlm_pxrd_analysis_*.txt` - VLM analysis results

## 🔧 For New Users

After cloning this repository:

1. **Copy the environment template:**
   ```bash
   cp .env.example .env
   ```

2. **Add your API keys to `.env`:**
   ```bash
   # Edit .env file
   ANTHROPIC_API_KEY=your_anthropic_key_here
   OPENAI_API_KEY=your_openai_key_here
   ```

3. **Verify setup:**
   ```bash
   python -c "from config.settings import load_env_file; import os; load_env_file(); print('✅ Keys loaded' if os.getenv('ANTHROPIC_API_KEY') else '❌ Keys missing')"
   ```

## ⚠️ Important Notes

- **Never commit `.env` files** to version control
- **API keys should be kept secret** and not shared
- **Each user needs their own API keys** from Anthropic and OpenAI
- **Cost monitoring recommended** - both APIs charge per use

## 🆘 If API Keys Were Accidentally Committed

If API keys were accidentally committed to git:

1. **Immediately revoke/regenerate the keys** in the respective dashboards
2. **Remove from git history:**
   ```bash
   git filter-branch --force --index-filter 'git rm --cached --ignore-unmatch .env' --prune-empty --tag-name-filter cat -- --all
   ```
3. **Force push to remote:**
   ```bash
   git push origin --force --all
   ```

## 📞 Support

For security questions or issues:
- Check API key setup in the main README.md
- Verify environment configuration in config/settings.py
- Test with the provided verification commands