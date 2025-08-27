#!/bin/bash
# unicode_fix_simple.sh - Fix corrupted Unicode characters

echo "Fixing Unicode in $1..."

# Create backup
cp "$1" "$1.bak"

# Use perl instead of sed for better Unicode handling
perl -i -pe '
s/Ãâ‚¬/π/g;
s/ÃƒÂ·/÷/g;
s/Ã¢Å"â€œ/✓/g;
s/Ã¢â€ â€™/→/g;
s/Ã¢ÂÅ/✗/g;
s/Ã¢Å"â€¦/✅/g;
s/Ã°Å¸Å¡â‚¬/🚀/g;
s/Ã°Å¸â€œÂ¡/🌐/g;
s/Ã°Å¸â€Å/🔗/g;
s/Ã°Å¸ÅÂ/📋/g;
s/Ã°Å¸Å½Â¯/🎯/g;
' "$1"

echo "Done! Backup saved as $1.bak"
